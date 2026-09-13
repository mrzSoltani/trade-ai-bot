from __future__ import annotations

import math
from datetime import datetime
from statistics import median
from typing import Any

import numpy as np
import pandas as pd

from .indicators import enrich


FEATURE_SET_VERSION = "technical-regime-pit-v2"
REGIME_MODEL_VERSION = "causal-regime-softmax-v1"
REGIME_LABELS = (
    "trending_bullish",
    "trending_bearish",
    "range",
    "high_volatility",
    "low_volatility",
    "liquidity_stress",
    "event_driven",
    "spread_stress",
)


def _finite_or_none(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    numeric = float(value)
    return numeric if math.isfinite(numeric) else None


def _percentile_rank(values: pd.Series, current: float | None) -> float:
    history = [
        float(item)
        for item in values.dropna().tolist()
        if math.isfinite(float(item))
    ]
    if current is None or not history:
        return 0.5
    return sum(item <= current for item in history) / len(history)


def _softmax(scores: dict[str, float]) -> dict[str, float]:
    maximum = max(scores.values())
    exponentials = {
        key: math.exp(min(50.0, value - maximum))
        for key, value in scores.items()
    }
    total = sum(exponentials.values())
    return {
        key: value / total
        for key, value in exponentials.items()
    }


def _regime_distribution(
    frame: pd.DataFrame,
    last: pd.Series,
) -> tuple[dict[str, float], dict[str, float | None]]:
    trend = _finite_or_none(last["trendStrength"])
    volatility = _finite_or_none(last["realizedVolatility"])
    volatility_rank = _percentile_rank(
        frame["realizedVolatility"],
        volatility,
    )
    trend_value = trend or 0.0
    trend_magnitude = abs(trend_value)

    volume = _finite_or_none(last.get("tickVolume"))
    volume_history = [
        float(value)
        for value in frame.get(
            "tickVolume",
            pd.Series(dtype=float),
        ).dropna()
        if math.isfinite(float(value)) and float(value) > 0
    ]
    volume_ratio = (
        volume / median(volume_history)
        if volume is not None and volume_history
        else None
    )

    spread = _finite_or_none(last.get("spread"))
    spread_history = [
        float(value)
        for value in frame.get(
            "spread",
            pd.Series(dtype=float),
        ).dropna()
        if math.isfinite(float(value)) and float(value) >= 0
    ]
    spread_ratio = (
        spread / max(median(spread_history), 1e-12)
        if spread is not None and spread_history
        else None
    )
    event_intensity = _finite_or_none(last.get("eventIntensity")) or 0.0

    scores = {
        "trending_bullish": max(0.0, trend_value) * 1.5,
        "trending_bearish": max(0.0, -trend_value) * 1.5,
        "range": max(0.0, 1.5 - trend_magnitude)
        + max(0.0, 0.5 - abs(volatility_rank - 0.5)),
        "high_volatility": max(0.0, (volatility_rank - 0.6) * 5),
        "low_volatility": max(0.0, (0.4 - volatility_rank) * 5),
        "liquidity_stress": (
            max(0.0, (0.7 - volume_ratio) * 4)
            if volume_ratio is not None
            else 0.0
        ),
        "event_driven": event_intensity * 4,
        "spread_stress": (
            max(0.0, (spread_ratio - 1.5) * 2)
            if spread_ratio is not None
            else 0.0
        ),
    }
    probabilities = _softmax(scores)
    diagnostics: dict[str, float | None] = {
        "trendStrength": trend,
        "volatilityRank": volatility_rank,
        "volumeRatio": volume_ratio,
        "spreadRatio": spread_ratio,
        "eventIntensity": event_intensity,
    }
    return probabilities, diagnostics


def _technical_score(last: pd.Series) -> float:
    weighted: list[tuple[float, float]] = []
    ema20 = _finite_or_none(last["ema20"])
    ema50 = _finite_or_none(last["ema50"])
    if ema20 is not None and ema50 is not None:
        weighted.append((1.0 if ema20 > ema50 else -1.0, 0.45))
    rsi = _finite_or_none(last["rsi14"])
    if rsi is not None:
        weighted.append(((rsi - 50) / 50, 0.25))
    macd = _finite_or_none(last["macd"])
    macd_signal = _finite_or_none(last["macdSignal"])
    if macd is not None and macd_signal is not None:
        weighted.append((1.0 if macd > macd_signal else -1.0, 0.30))
    total_weight = sum(weight for _, weight in weighted)
    if total_weight <= 0:
        return 0.0
    score = sum(value * weight for value, weight in weighted) / total_weight
    return max(-1.0, min(1.0, score))


def calculate(
    candles: list[dict[str, object]],
    *,
    as_of: datetime | None = None,
) -> dict[str, object]:
    """Calculate a point-in-time feature snapshot without future rows."""
    visible = [
        item
        for item in candles
        if as_of is None
        or (
            item.get("available_time")
            or item["timestamp"]
        )
        <= as_of
    ]
    if len(visible) < 50:
        raise ValueError("INSUFFICIENT_POINT_IN_TIME_CANDLES")
    frame = enrich(pd.DataFrame(visible))
    last = frame.iloc[-1]
    probabilities, regime_diagnostics = _regime_distribution(frame, last)
    regime = max(probabilities, key=probabilities.get)
    probability_entropy = -sum(
        probability * math.log(max(probability, 1e-12))
        for probability in probabilities.values()
    ) / math.log(len(probabilities))

    feature_names = (
        "ema20",
        "ema50",
        "ema200",
        "rsi14",
        "atr14",
        "macd",
        "macdSignal",
        "bollingerUpper",
        "bollingerMiddle",
        "bollingerLower",
        "logReturn1",
        "logReturn5",
        "logReturn15",
        "realizedVolatility",
        "parkinsonVolatility",
        "garmanKlassVolatility",
        "returnSkew20",
        "returnKurtosis20",
        "momentum20",
        "gapReturn",
        "trendStrength",
    )
    features = {
        name: _finite_or_none(last[name])
        for name in feature_names
    }
    range_window = frame.tail(min(100, len(frame)))
    support = _finite_or_none(range_window["low"].quantile(0.1))
    resistance = _finite_or_none(range_window["high"].quantile(0.9))
    features.update(
        {
            "regime": regime,
            "regimeProbabilities": probabilities,
            "regimeConfidence": probabilities[regime],
            "regimeEntropy": probability_entropy,
            "regimeDiagnostics": regime_diagnostics,
            "supportLevels": [support] if support is not None else [],
            "resistanceLevels": (
                [resistance] if resistance is not None else []
            ),
        }
    )
    last_timestamp = pd.Timestamp(last["timestamp"]).to_pydatetime()
    available_value = last.get("available_time")
    last_available = (
        pd.Timestamp(available_value).to_pydatetime()
        if available_value is not None and not pd.isna(available_value)
        else last_timestamp
    )
    missing_mask = {
        name: value is None
        for name, value in features.items()
        if name in feature_names
    }
    missing_mask.update(
        {
            "tickVolume": _finite_or_none(last.get("tickVolume")) is None,
            "realVolume": _finite_or_none(last.get("realVolume")) is None,
            "spread": _finite_or_none(last.get("spread")) is None,
        }
    )
    return {
        "timestamp": last_timestamp.isoformat(),
        "availableTime": last_available.isoformat(),
        "featureSetVersion": FEATURE_SET_VERSION,
        "features": features,
        "technical_score": _technical_score(last),
        "dataQuality": {
            "visibleCandleCount": len(visible),
            "missingMask": missing_mask,
            "complete": not any(missing_mask.values()),
        },
        "regimeModel": {
            "version": REGIME_MODEL_VERSION,
            "method": "causal_rule_based_softmax_baseline",
            "probabilistic": True,
            "futureLabelsUsed": False,
        },
        "pointInTime": {
            "asOf": as_of.isoformat() if as_of is not None else None,
            "eventTime": last_timestamp.isoformat(),
            "availableTime": last_available.isoformat(),
        },
    }
