from __future__ import annotations

import math
import random
from datetime import datetime
from statistics import mean, median, pstdev
from typing import Any


def _quantile(values: list[float], probability: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * min(1.0, max(0.0, probability))
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _drawdown(
    equity_curve: list[dict[str, Any]],
) -> tuple[float, float]:
    peak = 0.0
    maximum = 0.0
    peak_time: datetime | None = None
    underwater_start: datetime | None = None
    longest_seconds = 0.0
    for point in equity_curve:
        equity = float(point["equity"])
        timestamp = datetime.fromisoformat(str(point["timestamp"]))
        if equity >= peak:
            peak = equity
            peak_time = timestamp
            if underwater_start is not None:
                longest_seconds = max(
                    longest_seconds,
                    (timestamp - underwater_start).total_seconds(),
                )
                underwater_start = None
        elif peak > 0:
            maximum = max(maximum, (peak - equity) / peak)
            if underwater_start is None:
                underwater_start = peak_time or timestamp
    if underwater_start is not None and equity_curve:
        end = datetime.fromisoformat(str(equity_curve[-1]["timestamp"]))
        longest_seconds = max(
            longest_seconds,
            (end - underwater_start).total_seconds(),
        )
    return maximum, longest_seconds


def _bootstrap_total_return(
    trade_returns: list[float],
    seed: int,
    samples: int = 500,
) -> tuple[float, float]:
    if not trade_returns:
        return 0.0, 0.0
    generator = random.Random(seed)
    outcomes: list[float] = []
    for _ in range(samples):
        compounded = 1.0
        for _ in trade_returns:
            compounded *= 1 + generator.choice(trade_returns)
        outcomes.append(compounded - 1)
    return _quantile(outcomes, 0.025), _quantile(outcomes, 0.975)


def calculate_metrics(
    *,
    initial_balance: float,
    equity_curve: list[dict[str, Any]],
    trades: list[dict[str, Any]],
    costs: dict[str, float],
    rejected_orders: int,
    partial_fills: int,
    maximum_margin_utilization: float,
    seed: int,
) -> dict[str, float | int | None]:
    """Calculate transparent risk/performance metrics without fake values."""
    final_equity = (
        float(equity_curve[-1]["equity"])
        if equity_curve
        else initial_balance
    )
    total_return = final_equity / initial_balance - 1
    equity_returns: list[float] = []
    intervals: list[float] = []
    for left, right in zip(equity_curve, equity_curve[1:]):
        previous = float(left["equity"])
        current = float(right["equity"])
        if previous > 0:
            equity_returns.append(current / previous - 1)
        left_time = datetime.fromisoformat(str(left["timestamp"]))
        right_time = datetime.fromisoformat(str(right["timestamp"]))
        interval = (right_time - left_time).total_seconds()
        if interval > 0:
            intervals.append(interval)

    elapsed_seconds = 0.0
    if len(equity_curve) > 1:
        elapsed_seconds = (
            datetime.fromisoformat(str(equity_curve[-1]["timestamp"]))
            - datetime.fromisoformat(str(equity_curve[0]["timestamp"]))
        ).total_seconds()
    elapsed_years = elapsed_seconds / (365.25 * 24 * 60 * 60)
    annualized_return = (
        (final_equity / initial_balance) ** (1 / elapsed_years) - 1
        if elapsed_years > 0 and final_equity > 0
        else 0.0
    )
    interval_seconds = median(intervals) if intervals else 0.0
    periods_per_year = (
        365.25 * 24 * 60 * 60 / interval_seconds
        if interval_seconds > 0
        else 0.0
    )
    volatility = pstdev(equity_returns) if len(equity_returns) > 1 else 0.0
    annualized_volatility = (
        volatility * math.sqrt(periods_per_year)
        if periods_per_year > 0
        else 0.0
    )
    average_return = mean(equity_returns) if equity_returns else 0.0
    sharpe = (
        average_return / volatility * math.sqrt(periods_per_year)
        if volatility > 0 and periods_per_year > 0
        else 0.0
    )
    negative_returns = [min(0.0, item) for item in equity_returns]
    downside_deviation_period = (
        math.sqrt(mean([item * item for item in negative_returns]))
        if negative_returns
        else 0.0
    )
    sortino = (
        average_return
        / downside_deviation_period
        * math.sqrt(periods_per_year)
        if downside_deviation_period > 0 and periods_per_year > 0
        else 0.0
    )
    max_drawdown, drawdown_duration_seconds = _drawdown(equity_curve)
    calmar = annualized_return / max_drawdown if max_drawdown > 0 else 0.0
    positive_returns = sum(max(0.0, item) for item in equity_returns)
    negative_sum = abs(sum(min(0.0, item) for item in equity_returns))
    omega = positive_returns / negative_sum if negative_sum > 0 else 0.0
    var_95 = _quantile(equity_returns, 0.05)
    tail = [item for item in equity_returns if item <= var_95]
    cvar_95 = mean(tail) if tail else 0.0

    pnl_values = [float(trade["netPnl"]) for trade in trades]
    wins = [item for item in pnl_values if item > 0]
    losses = [item for item in pnl_values if item < 0]
    average_win = mean(wins) if wins else 0.0
    average_loss = mean(losses) if losses else 0.0
    trade_returns = [
        float(trade["netPnl"]) / max(float(trade["equityBefore"]), 1e-9)
        for trade in trades
    ]
    bootstrap_low, bootstrap_high = _bootstrap_total_return(
        trade_returns,
        seed,
    )
    holding_seconds = [
        (
            datetime.fromisoformat(str(trade["closedAt"]))
            - datetime.fromisoformat(str(trade["openedAt"]))
        ).total_seconds()
        for trade in trades
    ]
    exposure_seconds = sum(max(0.0, value) for value in holding_seconds)
    long_contribution = sum(
        float(trade["netPnl"])
        for trade in trades
        if trade["direction"] == "buy"
    )
    short_contribution = sum(
        float(trade["netPnl"])
        for trade in trades
        if trade["direction"] == "sell"
    )
    loss_probability = len(losses) / len(pnl_values) if pnl_values else 0.0
    payoff_ratio = (
        average_win / abs(average_loss)
        if average_loss < 0
        else 0.0
    )
    # A bounded diagnostic, not a promise: higher loss probability and a
    # payoff below one increase the estimate.
    risk_of_ruin = (
        min(1.0, max(0.0, loss_probability / max(payoff_ratio, 1e-9)) ** 10)
        if pnl_values and payoff_ratio > 0
        else (1.0 if losses and not wins else 0.0)
    )

    return {
        "total_return": total_return,
        "annualized_return": annualized_return,
        "annualized_volatility": annualized_volatility,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "calmar_ratio": calmar,
        "omega_ratio": omega,
        "maximum_drawdown": max_drawdown,
        "drawdown_duration_seconds": drawdown_duration_seconds,
        "var_95": var_95,
        "cvar_95": cvar_95,
        "downside_deviation": (
            downside_deviation_period * math.sqrt(periods_per_year)
            if periods_per_year > 0
            else 0.0
        ),
        "profit_factor": (
            sum(wins) / abs(sum(losses))
            if losses
            else 0.0
        ),
        "expectancy": mean(pnl_values) if pnl_values else 0.0,
        "win_rate": len(wins) / len(pnl_values) if pnl_values else 0.0,
        "average_win": average_win,
        "average_loss": average_loss,
        "payoff_ratio": payoff_ratio,
        "number_of_trades": len(trades),
        "turnover_lots": sum(float(trade["volume"]) for trade in trades),
        "average_holding_seconds": (
            mean(holding_seconds)
            if holding_seconds
            else 0.0
        ),
        "exposure_time": (
            min(1.0, exposure_seconds / elapsed_seconds)
            if elapsed_seconds > 0
            else 0.0
        ),
        "long_contribution": long_contribution,
        "short_contribution": short_contribution,
        "commission_cost": float(costs.get("commission", 0.0)),
        "spread_cost": float(costs.get("spread", 0.0)),
        "slippage_cost": float(costs.get("slippage", 0.0)),
        "swap_cost": float(costs.get("swap", 0.0)),
        "financing_cost": float(costs.get("financing", 0.0)),
        "market_impact_cost": float(costs.get("marketImpact", 0.0)),
        "latency_impact": float(costs.get("latency", 0.0)),
        # Latency is a diagnostic subset of slippage and must not be counted
        # twice in the cash cost total.
        "total_cost": sum(
            float(costs.get(key, 0.0))
            for key in (
                "spread",
                "commission",
                "slippage",
                "swap",
                "financing",
                "marketImpact",
            )
        ),
        "rejected_order_count": rejected_orders,
        "partial_fill_count": partial_fills,
        "maximum_margin_utilization": maximum_margin_utilization,
        "risk_of_ruin_estimate": risk_of_ruin,
        "bootstrap_total_return_ci_low": bootstrap_low,
        "bootstrap_total_return_ci_high": bootstrap_high,
    }
