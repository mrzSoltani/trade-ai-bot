from __future__ import annotations

from collections.abc import Sequence

import numpy as np


UNIFIED_SYMBOL_AWARE_STATE_VERSION = "unified-market-v7"
UNIFIED_LEGACY_STATE_VERSIONS = frozenset({"unified-market-v6"})
PRIMARY_UNIFIED_MODEL_TYPES = frozenset(
    {"unified_market_5m", "unified_market_15m", "unified_market_30m"}
)
UNIFIED_EVENT_MODEL_TYPES = frozenset(
    {"unified_impulse_5m", "unified_opportunity_5m"}
)
UNIFIED_KNOWN_SYMBOLS = ("EURUSD", "GBPUSD", "USDJPY", "XAUUSD", "DJIUSD")
UNIFIED_IDENTITY_FEATURE_NAMES = (
    "symbol_eurusd",
    "symbol_gbpusd",
    "symbol_usdjpy",
    "symbol_xauusd",
    "symbol_djiusd",
    "symbol_other",
    "asset_class_fx",
    "asset_class_metal",
    "asset_class_equity_index",
    "asset_class_other",
)
UNIFIED_SYMBOL_AWARE_FEATURE_COUNT = 242
UNIFIED_EVENT_SIDECAR_FEATURE_COUNT = 30
UNIFIED_EVENT_FEATURE_COUNT = (
    UNIFIED_SYMBOL_AWARE_FEATURE_COUNT + UNIFIED_EVENT_SIDECAR_FEATURE_COUNT
)
UNIFIED_EVENT_STATE_VERSION = (
    f"{UNIFIED_SYMBOL_AWARE_STATE_VERSION}+liquidity-sidecar-v1"
)
UNIFIED_PER_SYMBOL_ARTIFACT_SCHEMA_VERSION = 5
UNIFIED_PER_SYMBOL_CONTRACT_VERSION = "unified-per-symbol-estimator-v1"


def is_primary_unified_model(model_type: str | None) -> bool:
    return model_type in PRIMARY_UNIFIED_MODEL_TYPES


def is_symbol_scoped_unified_model(model_type: str | None) -> bool:
    """Return whether one artifact must represent exactly one instrument."""

    return model_type in PRIMARY_UNIFIED_MODEL_TYPES or model_type in UNIFIED_EVENT_MODEL_TYPES


def expected_identity(symbol: str) -> tuple[float, ...]:
    normalized = str(symbol).strip().upper()
    if not normalized:
        raise ValueError("UNIFIED_SYMBOL_REQUIRED")
    try:
        symbol_index = UNIFIED_KNOWN_SYMBOLS.index(normalized)
    except ValueError:
        symbol_index = len(UNIFIED_KNOWN_SYMBOLS)
    if symbol_index <= 2:
        asset_class_index = 0
    elif normalized == "XAUUSD":
        asset_class_index = 1
    elif normalized == "DJIUSD":
        asset_class_index = 2
    else:
        asset_class_index = 3
    return tuple(
        [float(index == symbol_index) for index in range(6)]
        + [float(index == asset_class_index) for index in range(4)]
    )


def normalize_unified_training_symbol(symbol: str | None) -> str:
    """Return the canonical symbol for one independently fitted estimator."""

    normalized = str(symbol or "").strip().upper()
    if not normalized:
        raise ValueError("UNIFIED_TRAINING_SYMBOL_REQUIRED")
    if normalized not in UNIFIED_KNOWN_SYMBOLS:
        raise ValueError("UNIFIED_TRAINING_SYMBOL_UNSUPPORTED")
    return normalized


def validate_symbol_aware_training_contract(
    *,
    model_type: str | None,
    state_version: str | None,
    feature_set_version: str | None,
    feature_names: Sequence[str],
    features: np.ndarray,
    symbols: Sequence[str] | None,
    training_symbol: str | None = None,
) -> str | None:
    """Require one exact symbol lineage for every primary Unified estimator.

    The v7 identity columns remain useful context, but they do not make a
    pooled cross-instrument estimator safe.  Each horizon is fitted and
    promoted independently for one supported symbol.
    """

    if not is_symbol_scoped_unified_model(model_type):
        return None
    primary_model = is_primary_unified_model(model_type)
    expected_state_version = (
        UNIFIED_SYMBOL_AWARE_STATE_VERSION
        if primary_model
        else UNIFIED_EVENT_STATE_VERSION
    )
    expected_feature_count = (
        UNIFIED_SYMBOL_AWARE_FEATURE_COUNT
        if primary_model
        else UNIFIED_EVENT_FEATURE_COUNT
    )
    if state_version in UNIFIED_LEGACY_STATE_VERSIONS:
        raise ValueError("UNIFIED_LEGACY_STATE_INCOMPATIBLE")
    if state_version != expected_state_version:
        raise ValueError("UNIFIED_SYMBOL_AWARE_STATE_REQUIRED")
    if feature_set_version != expected_state_version:
        raise ValueError("UNIFIED_SYMBOL_AWARE_FEATURE_SET_REQUIRED")
    if len(feature_names) != expected_feature_count:
        raise ValueError("UNIFIED_SYMBOL_AWARE_FEATURE_COUNT_MISMATCH")
    identity_offset = (
        UNIFIED_SYMBOL_AWARE_FEATURE_COUNT
        - len(UNIFIED_IDENTITY_FEATURE_NAMES)
    )
    identity_end = identity_offset + len(UNIFIED_IDENTITY_FEATURE_NAMES)
    if tuple(feature_names[identity_offset:identity_end]) != UNIFIED_IDENTITY_FEATURE_NAMES:
        raise ValueError("UNIFIED_SYMBOL_IDENTITY_FEATURES_MISSING")
    if symbols is None or len(symbols) != len(features):
        raise ValueError("UNIFIED_SYMBOL_LINEAGE_REQUIRED")
    normalized_training_symbol = normalize_unified_training_symbol(
        training_symbol
    )
    normalized_row_symbols = [str(value).strip().upper() for value in symbols]
    if any(not value for value in normalized_row_symbols):
        raise ValueError("UNIFIED_SYMBOL_LINEAGE_REQUIRED")
    if set(normalized_row_symbols) != {normalized_training_symbol}:
        raise ValueError("UNIFIED_POOLED_SYMBOL_TRAINING_FORBIDDEN")
    for index, symbol in enumerate(normalized_row_symbols):
        expected = np.asarray(expected_identity(symbol), dtype=np.float64)
        observed = np.asarray(
            features[index, identity_offset:identity_end],
            dtype=np.float64,
        )
        if observed.shape != expected.shape or not np.array_equal(observed, expected):
            raise ValueError("UNIFIED_ROW_SYMBOL_IDENTITY_MISMATCH")
    return normalized_training_symbol
