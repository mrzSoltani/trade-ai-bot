from __future__ import annotations

import math
from statistics import mean, pstdev
from typing import Any

from .schemas import BacktestRequest


MODEL_SIGNAL_STRATEGIES = {
    "technical_only",
    "news_only",
    "macro_only",
    "technical_news",
    "full_ensemble",
    "rl_policy_research_only",
}


def _direction(value: float, threshold: float) -> float:
    if value > threshold:
        return 1.0
    if value < -threshold:
        return -1.0
    return 0.0


def _returns(request: BacktestRequest, index: int, lookback: int) -> list[float]:
    start = max(1, index - lookback + 1)
    values: list[float] = []
    for cursor in range(start, index + 1):
        previous = request.candles[cursor - 1].close
        current = request.candles[cursor].close
        if previous > 0:
            values.append(current / previous - 1)
    return values


def causal_strategy_signal(
    request: BacktestRequest,
    index: int,
) -> float:
    """Return a target using observations available through ``index`` only."""
    strategy = request.strategy
    current = request.candles[index]
    if strategy == "no_trade":
        return 0.0
    if strategy == "fixed_exposure":
        return request.fixed_exposure_target
    if strategy in MODEL_SIGNAL_STRATEGIES:
        return current.signal

    if strategy == "sma_crossover":
        if index + 1 < request.slow_window:
            return 0.0
        closes = [item.close for item in request.candles[: index + 1]]
        fast = mean(closes[-request.fast_window :])
        slow = mean(closes[-request.slow_window :])
        return _direction(fast - slow, 0.0)

    if strategy == "breakout":
        if index < request.baseline_lookback:
            return 0.0
        history = request.candles[
            index - request.baseline_lookback : index
        ]
        if current.close > max(item.high for item in history):
            return 1.0
        if current.close < min(item.low for item in history):
            return -1.0
        return 0.0

    if strategy == "mean_reversion":
        if index + 1 < request.baseline_lookback:
            return 0.0
        closes = [
            item.close
            for item in request.candles[
                index - request.baseline_lookback + 1 : index + 1
            ]
        ]
        deviation = pstdev(closes)
        if deviation <= 0:
            return 0.0
        zscore = (current.close - mean(closes)) / deviation
        return _direction(-zscore, request.mean_reversion_zscore)

    if strategy == "volatility_targeting":
        base_signal = current.signal
        if abs(base_signal) < request.signal_threshold:
            return 0.0
        values = _returns(request, index, request.volatility_lookback)
        if len(values) < request.volatility_lookback:
            return 0.0
        realized = math.sqrt(mean(value * value for value in values))
        if realized <= 0:
            return 0.0
        scale = min(1.0, request.target_bar_volatility / realized)
        return max(-1.0, min(1.0, base_signal * scale))

    raise ValueError(f"UNSUPPORTED_STRATEGY:{strategy}")


def strategy_metadata(request: BacktestRequest) -> dict[str, Any]:
    """Expose assumptions so a baseline name cannot hide its mechanics."""
    common: dict[str, Any] = {
        "name": request.strategy,
        "causal": True,
        "signalTime": "bar_close",
        "fillTime": "next_bar_open_or_later",
    }
    if request.strategy == "fixed_exposure":
        common["target"] = request.fixed_exposure_target
    elif request.strategy == "sma_crossover":
        common.update(
            {
                "fastWindow": request.fast_window,
                "slowWindow": request.slow_window,
            }
        )
    elif request.strategy in {"breakout", "mean_reversion"}:
        common["lookback"] = request.baseline_lookback
        if request.strategy == "mean_reversion":
            common["entryZscore"] = request.mean_reversion_zscore
    elif request.strategy == "volatility_targeting":
        common.update(
            {
                "lookback": request.volatility_lookback,
                "targetBarVolatility": request.target_bar_volatility,
                "baseSignal": "candle.signal",
            }
        )
    elif request.strategy in MODEL_SIGNAL_STRATEGIES:
        common["baseSignal"] = "candle.signal"
    return common
