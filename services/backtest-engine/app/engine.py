from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

from .metrics import calculate_metrics
from .schemas import (
    BacktestCandle,
    BacktestComparisonRequest,
    BacktestRequest,
    ExecutionAssumptions,
)
from .strategies import causal_strategy_signal, strategy_metadata


COST_KEYS = (
    "spread",
    "commission",
    "slippage",
    "swap",
    "financing",
    "marketImpact",
    "latency",
)


def _empty_costs() -> dict[str, float]:
    return {key: 0.0 for key in COST_KEYS}


def _merge_costs(
    target: dict[str, float],
    source: dict[str, float],
    multiplier: float = 1.0,
) -> None:
    for key in COST_KEYS:
        target[key] = target.get(key, 0.0) + source.get(key, 0.0) * multiplier


@dataclass
class Position:
    direction: int
    volume: float
    entry_mid: float
    entry_price: float
    stop: float
    target: float
    opened_index: int
    opened_at: datetime
    equity_before: float
    margin: float
    entry_costs: dict[str, float] = field(default_factory=_empty_costs)


@dataclass
class PendingTarget:
    target: float
    decided_at: datetime
    available_at: datetime
    source_index: int


def _normalized_volume(
    raw: float,
    execution: ExecutionAssumptions,
) -> float:
    capped = min(max(0.0, raw), execution.max_lot)
    units = math.floor((capped + 1e-12) / execution.lot_step)
    normalized = units * execution.lot_step
    if normalized + 1e-12 < execution.min_lot:
        return 0.0
    decimals = max(
        0,
        min(
            8,
            len(f"{execution.lot_step:.8f}".rstrip("0").split(".")[-1]),
        ),
    )
    return round(normalized, decimals)


def _target_position(
    signal: float,
    threshold: float,
    execution: ExecutionAssumptions,
) -> tuple[int, float]:
    if abs(signal) < threshold:
        return 0, 0.0
    direction = 1 if signal > 0 else -1
    requested = abs(signal) * execution.max_target_lot
    return direction, _normalized_volume(requested, execution)


def _spread_price(
    candle: BacktestCandle,
    execution: ExecutionAssumptions,
) -> float:
    observed = (
        candle.ask - candle.bid
        if candle.ask is not None and candle.bid is not None
        else candle.spread_points * execution.point_size
    )
    return max(0.0, observed) * execution.spread_multiplier


def _fill_costs(
    candle: BacktestCandle,
    volume: float,
    reference_mid: float,
    execution: ExecutionAssumptions,
) -> tuple[dict[str, float], float]:
    stress = execution.cost_stress_multiplier
    spread_price = _spread_price(candle, execution) * stress
    range_points = max(
        0.0,
        (candle.high - candle.low) / execution.point_size,
    )
    no_latency_points = (
        execution.base_slippage_points
        + range_points
        * execution.slippage_range_factor
        * (1 + candle.event_intensity * execution.slippage_event_factor)
    ) * stress
    latency_multiplier = 1 + 0.25 * math.sqrt(
        execution.latency_ms / 1_000
    )
    slippage_points = no_latency_points * latency_multiplier
    latency_points = max(0.0, slippage_points - no_latency_points)
    notional = reference_mid * execution.contract_size * volume
    spread_cost = (
        spread_price / 2 * execution.contract_size * volume
    )
    slippage_cost = (
        slippage_points
        * execution.point_size
        * execution.contract_size
        * volume
    )
    latency_cost = (
        latency_points
        * execution.point_size
        * execution.contract_size
        * volume
    )
    market_impact = (
        notional
        * execution.market_impact_bps_per_lot
        * volume
        / 10_000
        * stress
    )
    commission = (
        execution.commission_per_lot_per_side * volume * stress
    )
    costs = {
        "spread": spread_cost,
        "commission": commission,
        "slippage": slippage_cost,
        "swap": 0.0,
        "financing": 0.0,
        "marketImpact": market_impact,
        # Diagnostic subset of slippage; not added twice to net PnL.
        "latency": latency_cost,
    }
    adverse_price = (
        spread_price / 2
        + slippage_points * execution.point_size
        + (
            market_impact
            / max(execution.contract_size * volume, 1e-12)
        )
    )
    return costs, adverse_price


def _cash_execution_cost(costs: dict[str, float]) -> float:
    return sum(
        costs.get(key, 0.0)
        for key in (
            "spread",
            "commission",
            "slippage",
            "marketImpact",
        )
    )


def _carrying_costs(
    position: Position,
    volume: float,
    closed_at: datetime,
    reference_mid: float,
    execution: ExecutionAssumptions,
) -> tuple[float, float]:
    held_days = max(0, (closed_at.date() - position.opened_at.date()).days)
    swap_rate = (
        execution.swap_long_per_lot_day
        if position.direction > 0
        else execution.swap_short_per_lot_day
    )
    # MT5 swap values may be negative costs or positive credits.
    swap_cash = swap_rate * volume * held_days
    notional = reference_mid * execution.contract_size * volume
    financing_cost = (
        notional
        * execution.financing_bps_annual
        / 10_000
        * held_days
        / 365.25
        * execution.cost_stress_multiplier
    )
    return swap_cash, financing_cost


def _unrealized(
    position: Position | None,
    reference_mid: float,
    execution: ExecutionAssumptions,
) -> float:
    if position is None:
        return 0.0
    return (
        (reference_mid - position.entry_mid)
        * position.direction
        * position.volume
        * execution.contract_size
    )


def _run_execution_simulator(
    request: BacktestRequest,
) -> dict[str, object]:
    execution = request.execution.model_copy(deep=True)
    if request.point_size is not None:
        execution.point_size = request.point_size
    if request.lot is not None:
        execution.max_target_lot = min(request.lot, execution.max_lot)

    generator = random.Random(execution.seed)
    balance = request.initial_balance
    position: Position | None = None
    pending: PendingTarget | None = None
    trades: list[dict[str, Any]] = []
    orders: list[dict[str, Any]] = []
    equity_curve: list[dict[str, Any]] = []
    total_costs = _empty_costs()
    daily_trades: dict[date, int] = defaultdict(int)
    daily_start_equity: dict[date, float] = {}
    blocked = 0
    rejected = 0
    partial_fills = 0
    maximum_margin_utilization = 0.0
    stop_points = max(
        request.stop_loss_points,
        execution.stop_level_points,
    )
    target_points = max(
        request.take_profit_points,
        stop_points * 2,
    )

    def current_equity(mid: float) -> float:
        return balance + _unrealized(position, mid, execution)

    def close_position(
        *,
        candle: BacktestCandle,
        index: int,
        volume: float,
        reference_mid: float,
        reason: str,
    ) -> None:
        nonlocal balance, position
        if position is None:
            return
        close_volume = min(position.volume, _normalized_volume(volume, execution))
        if close_volume <= 0:
            return
        ratio = close_volume / position.volume
        exit_costs, adverse_price = _fill_costs(
            candle,
            close_volume,
            reference_mid,
            execution,
        )
        exit_price = reference_mid - position.direction * adverse_price
        allocated_entry_costs = {
            key: value * ratio
            for key, value in position.entry_costs.items()
        }
        swap_cash, financing_cost = _carrying_costs(
            position,
            close_volume,
            candle.timestamp,
            reference_mid,
            execution,
        )
        exit_costs["swap"] = -swap_cash
        exit_costs["financing"] = financing_cost
        gross_pnl = (
            (reference_mid - position.entry_mid)
            * position.direction
            * close_volume
            * execution.contract_size
        )
        exit_cash_cost = _cash_execution_cost(exit_costs) + financing_cost
        balance += gross_pnl - exit_cash_cost + swap_cash
        trade_costs = _empty_costs()
        _merge_costs(trade_costs, allocated_entry_costs)
        _merge_costs(trade_costs, exit_costs)
        entry_cash_cost = _cash_execution_cost(allocated_entry_costs)
        net_pnl = (
            gross_pnl
            - entry_cash_cost
            - _cash_execution_cost(exit_costs)
            - financing_cost
            + swap_cash
        )
        initial_risk_cash = (
            stop_points
            * execution.point_size
            * execution.contract_size
            * close_volume
        )
        trades.append(
            {
                "direction": "buy" if position.direction > 0 else "sell",
                "volume": close_volume,
                "entryPrice": position.entry_price,
                "exitPrice": exit_price,
                "entryMid": position.entry_mid,
                "exitMid": reference_mid,
                "openedAt": position.opened_at.isoformat(),
                "closedAt": candle.timestamp.isoformat(),
                "holdingBars": max(1, index - position.opened_index + 1),
                "grossPnl": gross_pnl,
                "netPnl": net_pnl,
                "pnl": net_pnl,
                "rMultiple": (
                    net_pnl / initial_risk_cash
                    if initial_risk_cash > 0
                    else 0.0
                ),
                "reason": reason,
                "costs": trade_costs,
                "equityBefore": position.equity_before,
                "equityAfter": balance,
            }
        )
        _merge_costs(total_costs, exit_costs)
        remaining = position.volume - close_volume
        if remaining + 1e-12 < execution.min_lot:
            position = None
            return
        position.volume = round(remaining, 8)
        position.margin *= 1 - ratio
        for key in COST_KEYS:
            position.entry_costs[key] -= allocated_entry_costs[key]

    def open_position(
        *,
        candle: BacktestCandle,
        index: int,
        direction: int,
        requested_volume: float,
        reason: str,
    ) -> float:
        nonlocal balance, position, rejected, partial_fills
        normalized = _normalized_volume(requested_volume, execution)
        order: dict[str, Any] = {
            "timestamp": candle.timestamp.isoformat(),
            "direction": "buy" if direction > 0 else "sell",
            "requestedVolume": requested_volume,
            "filledVolume": 0.0,
            "status": "rejected",
            "reason": "",
            "latencyMs": execution.latency_ms,
        }
        if normalized <= 0:
            order["reason"] = "VOLUME_BELOW_MINIMUM_OR_STEP"
            orders.append(order)
            rejected += 1
            return 0.0
        if generator.random() < execution.rejection_probability:
            order["reason"] = "SIMULATED_BROKER_REJECTION"
            orders.append(order)
            rejected += 1
            return 0.0
        filled = normalized
        if generator.random() < execution.partial_fill_probability:
            fraction = generator.uniform(
                execution.minimum_fill_fraction,
                1.0,
            )
            filled = _normalized_volume(normalized * fraction, execution)
            if filled <= 0:
                order["reason"] = "PARTIAL_FILL_BELOW_MINIMUM"
                orders.append(order)
                rejected += 1
                return 0.0
            if filled < normalized:
                partial_fills += 1
                order["status"] = "partial"
        reference_mid = candle.open
        margin = (
            reference_mid
            * execution.contract_size
            * filled
            / execution.leverage
        )
        used_margin = position.margin if position is not None else 0.0
        if margin > max(0.0, current_equity(reference_mid) - used_margin):
            order["reason"] = "INSUFFICIENT_FREE_MARGIN"
            orders.append(order)
            rejected += 1
            return 0.0
        costs, adverse_price = _fill_costs(
            candle,
            filled,
            reference_mid,
            execution,
        )
        entry_price = reference_mid + direction * adverse_price
        balance -= _cash_execution_cost(costs)
        _merge_costs(total_costs, costs)
        if position is None:
            position = Position(
                direction=direction,
                volume=filled,
                entry_mid=reference_mid,
                entry_price=entry_price,
                stop=entry_price
                - direction * stop_points * execution.point_size,
                target=entry_price
                + direction * target_points * execution.point_size,
                opened_index=index,
                opened_at=candle.timestamp,
                equity_before=balance + _cash_execution_cost(costs),
                margin=margin,
                entry_costs=costs,
            )
        else:
            old_volume = position.volume
            new_volume = old_volume + filled
            position.entry_mid = (
                position.entry_mid * old_volume + reference_mid * filled
            ) / new_volume
            position.entry_price = (
                position.entry_price * old_volume + entry_price * filled
            ) / new_volume
            position.volume = new_volume
            position.margin += margin
            _merge_costs(position.entry_costs, costs)
            position.stop = (
                position.entry_price
                - direction * stop_points * execution.point_size
            )
            position.target = (
                position.entry_price
                + direction * target_points * execution.point_size
            )
        order["filledVolume"] = filled
        order["status"] = (
            order["status"] if order["status"] == "partial" else "filled"
        )
        order["reason"] = reason
        order["requestedPrice"] = reference_mid
        order["executedPrice"] = entry_price
        order["costs"] = costs
        orders.append(order)
        return filled

    def execute_target(
        target: PendingTarget,
        candle: BacktestCandle,
        index: int,
    ) -> None:
        nonlocal blocked, position
        current_direction = position.direction if position else 0
        current_volume = position.volume if position else 0.0
        desired_direction, desired_volume = _target_position(
            target.target,
            request.signal_threshold,
            execution,
        )
        increasing = (
            desired_direction != 0
            and (
                current_direction == 0
                or desired_direction != current_direction
                or desired_volume > current_volume + 1e-12
            )
        )
        if target.available_at > candle.timestamp:
            blocked += 1
            orders.append(
                {
                    "timestamp": candle.timestamp.isoformat(),
                    "status": "blocked",
                    "reason": "SIGNAL_NOT_AVAILABLE_AT_FILL_TIME",
                    "requestedTarget": target.target,
                }
            )
            return
        if not candle.market_open or candle.stale:
            blocked += 1
            orders.append(
                {
                    "timestamp": candle.timestamp.isoformat(),
                    "status": "blocked",
                    "reason": (
                        "MARKET_CLOSED"
                        if not candle.market_open
                        else "STALE_PRICE"
                    ),
                    "requestedTarget": target.target,
                }
            )
            return
        day = candle.timestamp.date()
        equity = current_equity(candle.open)
        daily_start_equity.setdefault(day, equity)
        daily_drawdown = (
            (daily_start_equity[day] - equity)
            / max(daily_start_equity[day], 1e-12)
        )
        if increasing and (
            candle.news_blackout
            or daily_drawdown >= request.max_daily_drawdown
            or daily_trades[day] >= request.max_trades_per_day
        ):
            blocked += 1
            reason = (
                "NEWS_BLACKOUT"
                if candle.news_blackout
                else "DAILY_DRAWDOWN_LIMIT"
                if daily_drawdown >= request.max_daily_drawdown
                else "MAX_DAILY_TRADES"
            )
            orders.append(
                {
                    "timestamp": candle.timestamp.isoformat(),
                    "status": "blocked",
                    "reason": reason,
                    "requestedTarget": target.target,
                }
            )
            return

        if position is not None and (
            desired_direction == 0
            or desired_direction != position.direction
            or desired_volume < position.volume - 1e-12
        ):
            close_volume = (
                position.volume
                if desired_direction != position.direction
                else position.volume - desired_volume
            )
            close_position(
                candle=candle,
                index=index,
                volume=close_volume,
                reference_mid=candle.open,
                reason=(
                    "target_flat"
                    if desired_direction == 0
                    else "target_reverse"
                    if desired_direction != position.direction
                    else "partial_reduce"
                ),
            )
        if desired_direction == 0:
            return
        current_volume = (
            position.volume
            if position is not None
            and position.direction == desired_direction
            else 0.0
        )
        delta = max(0.0, desired_volume - current_volume)
        if delta > 0:
            filled = open_position(
                candle=candle,
                index=index,
                direction=desired_direction,
                requested_volume=delta,
                reason="target_position",
            )
            if filled > 0 and current_volume <= 0:
                daily_trades[day] += 1

    for index, candle in enumerate(request.candles):
        # Protective orders already resting at the broker have priority over a
        # newly submitted target order when the market opens through a barrier.
        # Otherwise scaling into a position at the adverse open can move its
        # average entry and stop before the old stop is applied, creating
        # impossible backtest profits.
        if position is not None and candle.market_open and not candle.stale:
            gap_stop_hit = (
                candle.open <= position.stop
                if position.direction > 0
                else candle.open >= position.stop
            )
            gap_target_hit = (
                candle.open >= position.target
                if position.direction > 0
                else candle.open <= position.target
            )
            if gap_stop_hit:
                close_position(
                    candle=candle,
                    index=index,
                    volume=position.volume,
                    reference_mid=candle.open,
                    reason="gap_stop_loss",
                )
            elif gap_target_hit:
                close_position(
                    candle=candle,
                    index=index,
                    volume=position.volume,
                    reference_mid=position.target,
                    reason="take_profit",
                )

        if pending is not None:
            execute_target(pending, candle, index)
            pending = None

        if position is not None and candle.market_open and not candle.stale:
            stop_hit = (
                candle.low <= position.stop
                if position.direction > 0
                else candle.high >= position.stop
            )
            target_hit = (
                candle.high >= position.target
                if position.direction > 0
                else candle.low <= position.target
            )
            if stop_hit:
                close_position(
                    candle=candle,
                    index=index,
                    volume=position.volume,
                    reference_mid=position.stop,
                    reason="stop_loss",
                )
            elif target_hit and position is not None:
                close_position(
                    candle=candle,
                    index=index,
                    volume=position.volume,
                    reference_mid=position.target,
                    reason="take_profit",
                )

        mark_equity = current_equity(candle.close)
        if position is not None and position.margin > 0:
            margin_utilization = position.margin / max(mark_equity, 1e-12)
            maximum_margin_utilization = max(
                maximum_margin_utilization,
                margin_utilization,
            )
            margin_level = mark_equity / position.margin
            if margin_level <= execution.stop_out_level:
                close_position(
                    candle=candle,
                    index=index,
                    volume=position.volume,
                    reference_mid=candle.close,
                    reason="margin_stop_out",
                )
                mark_equity = current_equity(candle.close)
        equity_curve.append(
            {
                "timestamp": candle.timestamp.isoformat(),
                "balance": balance,
                "equity": mark_equity,
                "margin": position.margin if position else 0.0,
                "position": (
                    position.direction * position.volume
                    if position
                    else 0.0
                ),
            }
        )
        daily_start_equity.setdefault(candle.timestamp.date(), mark_equity)

        decision_signal = causal_strategy_signal(request, index)
        equity_curve[-1]["sourceSignal"] = candle.signal
        equity_curve[-1]["decisionSignal"] = decision_signal
        if index < len(request.candles) - 1:
            next_timestamp = request.candles[index + 1].timestamp
            available_at = candle.available_time or next_timestamp
            equity_curve[-1]["decisionAvailableAt"] = (
                available_at.isoformat()
            )
            pending = PendingTarget(
                target=decision_signal,
                decided_at=candle.timestamp,
                available_at=available_at,
                source_index=index,
            )

    if position is not None:
        final_candle = request.candles[-1]
        close_position(
            candle=final_candle,
            index=len(request.candles) - 1,
            volume=position.volume,
            reference_mid=final_candle.close,
            reason="end_of_data",
        )
        equity_curve[-1] = {
            **equity_curve[-1],
            "balance": balance,
            "equity": balance,
            "margin": 0.0,
            "position": 0.0,
        }

    metrics = calculate_metrics(
        initial_balance=request.initial_balance,
        equity_curve=equity_curve,
        trades=trades,
        costs=total_costs,
        rejected_orders=rejected,
        partial_fills=partial_fills,
        maximum_margin_utilization=maximum_margin_utilization,
        seed=execution.seed,
    )
    metrics["blocked_trades_count"] = blocked
    metrics["best_trade"] = (
        max(float(trade["netPnl"]) for trade in trades)
        if trades
        else 0.0
    )
    metrics["worst_trade"] = (
        min(float(trade["netPnl"]) for trade in trades)
        if trades
        else 0.0
    )
    net_trade_pnl = sum(float(trade["netPnl"]) for trade in trades)
    accounting_error = (
        balance - request.initial_balance - net_trade_pnl
    )
    tolerance = max(1e-7, abs(balance) * 1e-10)
    if abs(accounting_error) > tolerance:
        raise RuntimeError(
            "BACKTEST_ACCOUNTING_INVARIANT_FAILED:"
            f"{accounting_error:.12f}"
        )
    return {
        "backtest_id": request.backtest_id,
        "strategy": request.strategy,
        "status": "completed",
        "executionModelVersion": execution.version,
        "strategyMetadata": strategy_metadata(request),
        "causality": {
            "decisionAt": "bar_close",
            "earliestFill": "next_bar_open",
            "pointInTimeAvailabilityEnforced": True,
            "ambiguousBarrierPolicy": "stop_first",
            "gapPolicy": "adverse_open",
        },
        "metrics": metrics,
        "costs": total_costs,
        "trades": trades,
        "orders": orders,
        "equityCurve": equity_curve,
        "final_balance": balance,
        "accountingInvariant": {
            "passed": True,
            "error": accounting_error,
            "tolerance": tolerance,
        },
    }


def run_backtest(request: BacktestRequest) -> dict[str, object]:
    """Run the deterministic, cost-aware execution simulator."""
    return _run_execution_simulator(request)


def compare_backtests(
    request: BacktestComparisonRequest,
) -> dict[str, object]:
    """Compare baselines under identical data and execution assumptions."""
    results: list[dict[str, object]] = []
    for strategy in request.strategies:
        candidate = request.base.model_copy(
            update={
                "backtest_id": f"{request.comparison_id}:{strategy}",
                "strategy": strategy,
            },
            deep=True,
        )
        result = run_backtest(candidate)
        metrics = result["metrics"]
        assert isinstance(metrics, dict)
        results.append(
            {
                "strategy": strategy,
                "backtestId": result["backtest_id"],
                "totalReturn": metrics["total_return"],
                "maximumDrawdown": metrics["maximum_drawdown"],
                "sharpeRatio": metrics["sharpe_ratio"],
                "numberOfTrades": metrics["number_of_trades"],
                "totalCost": metrics["total_cost"],
                "result": result,
            }
        )
    leaderboard = sorted(
        results,
        key=lambda item: (
            float(item["totalReturn"]),
            -float(item["maximumDrawdown"]),
        ),
        reverse=True,
    )
    return {
        "comparisonId": request.comparison_id,
        "status": "completed",
        "rankingWarning": (
            "In-sample ranking is descriptive only; promotion requires "
            "purged walk-forward and a locked holdout."
        ),
        "leaderboard": leaderboard,
    }
