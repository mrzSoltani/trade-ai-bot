import math
import unittest
from datetime import datetime, timedelta, timezone

from pydantic import ValidationError

from app.engine import compare_backtests, run_backtest
from app.schemas import (
    BacktestCandle,
    BacktestComparisonRequest,
    BacktestRequest,
    ExecutionAssumptions,
)
from app.strategies import causal_strategy_signal


def market(
    *,
    signals: list[float] | None = None,
    prices: list[float] | None = None,
    spread_points: float = 0,
    count: int = 80,
) -> list[BacktestCandle]:
    start = datetime(2025, 1, 6, 8, 0, tzinfo=timezone.utc)
    values = prices or [1.1 + index * 0.00001 for index in range(count)]
    if len(values) < count:
        values = values + [values[-1]] * (count - len(values))
    signal_values = signals or [0.0] * count
    if len(signal_values) < count:
        signal_values = signal_values + [0.0] * (
            count - len(signal_values)
        )
    return [
        BacktestCandle(
            timestamp=start + timedelta(minutes=index),
            open=values[index],
            high=values[index] + 0.00002,
            low=values[index] - 0.00002,
            close=values[index],
            signal=signal_values[index],
            spread_points=spread_points,
        )
        for index in range(count)
    ]


def assumptions(**overrides: object) -> ExecutionAssumptions:
    values: dict[str, object] = {
        "point_size": 0.00001,
        "contract_size": 100_000,
        "min_lot": 0.01,
        "max_lot": 10,
        "lot_step": 0.01,
        "max_target_lot": 0.1,
        "base_slippage_points": 0,
        "slippage_range_factor": 0,
        "latency_ms": 0,
        "leverage": 100,
        "seed": 17,
    }
    values.update(overrides)
    return ExecutionAssumptions(**values)


def request(
    *,
    strategy: str = "technical_only",
    candles: list[BacktestCandle] | None = None,
    execution: ExecutionAssumptions | None = None,
    **overrides: object,
) -> BacktestRequest:
    values: dict[str, object] = {
        "backtest_id": "unit-test",
        "strategy": strategy,
        "candles": candles or market(),
        "execution": execution or assumptions(),
        "stop_loss_points": 1_000,
        "take_profit_points": 2_000,
        "max_trades_per_day": 500,
        "max_daily_drawdown": 0.5,
    }
    values.update(overrides)
    return BacktestRequest(**values)


class BacktestEngineTests(unittest.TestCase):
    def test_signal_fills_no_earlier_than_next_bar(self) -> None:
        candles = market(signals=[1, 0])
        result = run_backtest(request(candles=candles))
        fills = [
            item
            for item in result["orders"]
            if item["status"] in {"filled", "partial"}
        ]
        self.assertGreaterEqual(len(fills), 1)
        self.assertEqual(
            fills[0]["timestamp"],
            candles[1].timestamp.isoformat(),
        )
        self.assertNotEqual(
            fills[0]["timestamp"],
            candles[0].timestamp.isoformat(),
        )

    def test_delayed_signal_is_blocked_fail_closed(self) -> None:
        candles = market(signals=[1, 0])
        candles[0].available_time = candles[5].timestamp
        result = run_backtest(request(candles=candles))
        self.assertEqual(result["metrics"]["number_of_trades"], 0)
        reasons = [item["reason"] for item in result["orders"]]
        self.assertIn("SIGNAL_NOT_AVAILABLE_AT_FILL_TIME", reasons)

    def test_no_trade_baseline_never_uses_source_signal(self) -> None:
        candles = market(signals=[1] * 80)
        result = run_backtest(
            request(strategy="no_trade", candles=candles)
        )
        self.assertEqual(result["trades"], [])
        self.assertEqual(result["metrics"]["total_cost"], 0)
        self.assertEqual(result["final_balance"], 10_000)

    def test_spread_stress_monotonically_reduces_balance(self) -> None:
        narrow = run_backtest(
            request(
                strategy="fixed_exposure",
                candles=market(spread_points=1),
            )
        )
        wide = run_backtest(
            request(
                strategy="fixed_exposure",
                candles=market(spread_points=30),
            )
        )
        self.assertGreater(
            wide["metrics"]["spread_cost"],
            narrow["metrics"]["spread_cost"],
        )
        self.assertLess(wide["final_balance"], narrow["final_balance"])

    def test_gap_through_stop_uses_adverse_open(self) -> None:
        prices = [1.1, 1.1, 1.095] + [1.095] * 77
        candles = market(signals=[1, 1, 0], prices=prices)
        candles[2].high = 1.0951
        candles[2].low = 1.0949
        result = run_backtest(
            request(
                candles=candles,
                stop_loss_points=200,
                take_profit_points=400,
            )
        )
        self.assertEqual(result["trades"][0]["reason"], "gap_stop_loss")
        self.assertEqual(result["trades"][0]["exitMid"], candles[2].open)

    def test_gap_stop_precedes_pending_scale_in(self) -> None:
        candles = market(signals=[0.5, 1.0, 0.0])
        candles[2].open = 1.089
        candles[2].high = 1.0892
        candles[2].low = 1.0888
        candles[2].close = 1.089
        result = run_backtest(
            request(
                candles=candles,
                stop_loss_points=1_000,
                take_profit_points=2_000,
            )
        )
        first_trade = result["trades"][0]
        self.assertEqual(first_trade["reason"], "gap_stop_loss")
        self.assertEqual(first_trade["exitMid"], candles[2].open)
        self.assertEqual(first_trade["volume"], 0.05)

    def test_seeded_partial_fills_are_deterministic(self) -> None:
        execution = assumptions(
            partial_fill_probability=1,
            minimum_fill_fraction=0.5,
            seed=987,
        )
        first = run_backtest(
            request(strategy="fixed_exposure", execution=execution)
        )
        second = run_backtest(
            request(strategy="fixed_exposure", execution=execution)
        )
        self.assertEqual(first["orders"], second["orders"])
        self.assertGreater(first["metrics"]["partial_fill_count"], 0)

    def test_rejection_is_deterministic_and_accounted(self) -> None:
        result = run_backtest(
            request(
                strategy="fixed_exposure",
                execution=assumptions(rejection_probability=1),
            )
        )
        self.assertEqual(result["trades"], [])
        self.assertGreater(result["metrics"]["rejected_order_count"], 0)
        self.assertEqual(result["final_balance"], 10_000)

    def test_cash_and_trade_ledger_conserve_equity(self) -> None:
        result = run_backtest(
            request(
                strategy="fixed_exposure",
                candles=market(spread_points=7),
                execution=assumptions(
                    commission_per_lot_per_side=3.5,
                    base_slippage_points=2,
                    market_impact_bps_per_lot=0.2,
                ),
            )
        )
        trade_pnl = sum(item["netPnl"] for item in result["trades"])
        self.assertAlmostEqual(
            result["final_balance"],
            10_000 + trade_pnl,
            places=7,
        )
        self.assertTrue(result["accountingInvariant"]["passed"])
        costs = result["costs"]
        expected_cost = sum(
            costs[key]
            for key in (
                "spread",
                "commission",
                "slippage",
                "swap",
                "financing",
                "marketImpact",
            )
        )
        self.assertAlmostEqual(
            result["metrics"]["total_cost"],
            expected_cost,
            places=8,
        )

    def test_baseline_signal_is_invariant_to_future_mutation(self) -> None:
        base = market(
            prices=[1.1 + index * 0.0001 for index in range(80)]
        )
        mutated = [item.model_copy(deep=True) for item in base]
        for index in range(50, 80):
            mutated[index].open = 2.0
            mutated[index].high = 2.0002
            mutated[index].low = 1.9998
            mutated[index].close = 2.0
        first = request(strategy="sma_crossover", candles=base)
        second = request(strategy="sma_crossover", candles=mutated)
        self.assertEqual(
            [causal_strategy_signal(first, index) for index in range(50)],
            [causal_strategy_signal(second, index) for index in range(50)],
        )

    def test_comparison_uses_shared_cost_contract(self) -> None:
        base = request(
            strategy="technical_only",
            candles=market(signals=[1] * 80, spread_points=3),
        )
        comparison = compare_backtests(
            BacktestComparisonRequest(
                comparison_id="baseline-test",
                base=base,
                strategies=["no_trade", "fixed_exposure"],
            )
        )
        self.assertEqual(len(comparison["leaderboard"]), 2)
        by_name = {
            item["strategy"]: item
            for item in comparison["leaderboard"]
        }
        self.assertEqual(
            by_name["no_trade"]["result"]["executionModelVersion"],
            by_name["fixed_exposure"]["result"][
                "executionModelVersion"
            ],
        )

    def test_non_finite_prices_are_rejected_at_boundary(self) -> None:
        with self.assertRaises(ValidationError):
            BacktestCandle(
                timestamp=datetime.now(timezone.utc),
                open=math.nan,
                high=1.1,
                low=1.0,
                close=1.05,
            )

    def test_naive_timestamps_are_rejected_at_boundary(self) -> None:
        with self.assertRaises(ValidationError):
            BacktestCandle(
                timestamp=datetime(2025, 1, 1),
                open=1.0,
                high=1.1,
                low=0.9,
                close=1.0,
            )

    def test_sub_minimum_lot_stays_flat(self) -> None:
        result = run_backtest(
            request(
                strategy="fixed_exposure",
                execution=assumptions(
                    min_lot=0.01,
                    lot_step=0.01,
                    max_target_lot=0.005,
                ),
            )
        )
        self.assertEqual(result["trades"], [])
        self.assertEqual(result["final_balance"], 10_000)


if __name__ == "__main__":
    unittest.main()
