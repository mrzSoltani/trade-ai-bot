from __future__ import annotations

import numpy as np
import pandas as pd


def enrich(frame: pd.DataFrame) -> pd.DataFrame:
    """Build causal rolling indicators; every row uses that row and its past."""
    output = frame.copy()
    close = output["close"].astype(float)
    high = output["high"].astype(float)
    low = output["low"].astype(float)
    opening = output["open"].astype(float)

    output["logReturn1"] = np.log(close / close.shift(1))
    for horizon in (5, 15):
        output[f"logReturn{horizon}"] = np.log(
            close / close.shift(horizon)
        )
    output["ema20"] = close.ewm(
        span=20,
        adjust=False,
        min_periods=20,
    ).mean()
    output["ema50"] = close.ewm(
        span=50,
        adjust=False,
        min_periods=50,
    ).mean()
    output["ema200"] = close.ewm(
        span=200,
        adjust=False,
        min_periods=200,
    ).mean()

    delta = close.diff()
    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)
    average_gain = gains.ewm(
        alpha=1 / 14,
        adjust=False,
        min_periods=14,
    ).mean()
    average_loss = losses.ewm(
        alpha=1 / 14,
        adjust=False,
        min_periods=14,
    ).mean()
    relative_strength = average_gain / average_loss.replace(0, np.nan)
    rsi = 100 - 100 / (1 + relative_strength)
    rsi = rsi.mask((average_loss == 0) & (average_gain > 0), 100)
    rsi = rsi.mask((average_loss == 0) & (average_gain == 0), 50)
    output["rsi14"] = rsi

    true_range = pd.concat(
        [
            high - low,
            (high - close.shift()).abs(),
            (low - close.shift()).abs(),
        ],
        axis=1,
    ).max(axis=1)
    output["atr14"] = true_range.rolling(14, min_periods=14).mean()
    macd_fast = close.ewm(span=12, adjust=False).mean()
    macd_slow = close.ewm(span=26, adjust=False).mean()
    output["macd"] = macd_fast - macd_slow
    output["macdSignal"] = output["macd"].ewm(
        span=9,
        adjust=False,
    ).mean()

    middle = close.rolling(20, min_periods=20).mean()
    standard_deviation = close.rolling(20, min_periods=20).std(ddof=0)
    output["bollingerUpper"] = middle + 2 * standard_deviation
    output["bollingerMiddle"] = middle
    output["bollingerLower"] = middle - 2 * standard_deviation

    output["realizedVolatility"] = output["logReturn1"].rolling(
        20,
        min_periods=20,
    ).std(ddof=0)
    log_high_low = np.log(high / low)
    output["parkinsonVolatility"] = np.sqrt(
        log_high_low.pow(2).rolling(20, min_periods=20).mean()
        / (4 * np.log(2))
    )
    log_close_open = np.log(close / opening)
    garman_klass_variance = (
        0.5 * log_high_low.pow(2)
        - (2 * np.log(2) - 1) * log_close_open.pow(2)
    )
    output["garmanKlassVolatility"] = np.sqrt(
        garman_klass_variance.clip(lower=0).rolling(
            20,
            min_periods=20,
        ).mean()
    )
    output["returnSkew20"] = output["logReturn1"].rolling(
        20,
        min_periods=20,
    ).skew()
    output["returnKurtosis20"] = output["logReturn1"].rolling(
        20,
        min_periods=20,
    ).kurt()
    output["momentum20"] = close / close.shift(20) - 1
    output["gapReturn"] = opening / close.shift(1) - 1
    output["bodySize"] = (close - opening).abs()
    output["wickSize"] = (high - low) - output["bodySize"]
    output["trendStrength"] = (
        (output["ema20"] - output["ema50"])
        / output["atr14"].replace(0, np.nan)
    )
    return output
