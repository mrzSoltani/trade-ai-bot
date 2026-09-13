import numpy as np


def load_arrays(
    features: list[list[float]],
    prices: list[float],
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(features, dtype=np.float32)
    close = np.asarray(prices, dtype=np.float64)
    if values.ndim != 2 or len(values) != len(close):
        raise ValueError("FEATURE_PRICE_LENGTH_MISMATCH")
    if not np.all(np.isfinite(values)):
        raise ValueError("FEATURES_MUST_BE_FINITE")
    if not np.all(np.isfinite(close)) or np.any(close <= 0):
        raise ValueError("PRICES_MUST_BE_POSITIVE_AND_FINITE")
    return values, close
