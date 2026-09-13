from __future__ import annotations

from collections import OrderedDict
from datetime import datetime, timezone
from hashlib import sha256
import math
from pathlib import Path
from threading import RLock
from typing import Any

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException

from .config import settings
from .schemas import PredictionRequest, PredictionResponse

app = FastAPI(title="Model Inference", version="0.2.0")
SEQUENCE_NEURAL_ALGORITHMS = frozenset(
    {"temporal_cnn", "patchtst", "causal_ssm"}
)
FLAT_NEURAL_ALGORITHMS = frozenset({"tabm"})
SEQUENCE_INPUT_CONTRACT_VERSION = "causal-sequence-v1"
SIGNED_DIRECTION_THRESHOLD_CONTRACT = (
    "signed_direction_vs_flat_margin_calibration_v1"
)
PRIMARY_UNIFIED_MODEL_TYPES = frozenset(
    {"unified_market_5m", "unified_market_15m", "unified_market_30m"}
)
UNIFIED_SYMBOL_AWARE_STATE_VERSION = "unified-market-v7"
UNIFIED_KNOWN_SYMBOLS = frozenset(
    {"EURUSD", "GBPUSD", "USDJPY", "XAUUSD", "DJIUSD"}
)
UNIFIED_PER_SYMBOL_ARTIFACT_SCHEMA_VERSION = 5
UNIFIED_PER_SYMBOL_CONTRACT_VERSION = "unified-per-symbol-estimator-v1"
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


def _expected_unified_identity(symbol: str) -> np.ndarray:
    ordered_symbols = ("EURUSD", "GBPUSD", "USDJPY", "XAUUSD", "DJIUSD")
    symbol_index = ordered_symbols.index(symbol)
    asset_class_index = (
        0
        if symbol_index <= 2
        else (1 if symbol == "XAUUSD" else 2)
    )
    return np.asarray(
        [float(index == symbol_index) for index in range(6)]
        + [float(index == asset_class_index) for index in range(4)],
        dtype=np.float64,
    )
ARTIFACT_CACHE_MAX_ITEMS = 4
ArtifactCacheKey = tuple[str, int, int, int | None, int | None]
_artifact_cache: OrderedDict[ArtifactCacheKey, dict[str, Any]] = OrderedDict()
_artifact_cache_lock = RLock()


def _sequence_contract(payload: dict[str, Any]) -> dict[str, Any] | None:
    """Return a validated causal-sequence contract or fail closed.

    A sequence algorithm must never silently fall back to the flat feature
    path when artifact metadata is missing or corrupt. Conversely, a flat
    algorithm cannot opt into the sequence request surface merely by carrying
    an unrelated ``input_contract`` dictionary.
    """

    algorithm = payload.get("algorithm")
    contract = payload.get("input_contract")
    is_sequence_algorithm = algorithm in SEQUENCE_NEURAL_ALGORITHMS
    is_sequence_contract = (
        isinstance(contract, dict)
        and contract.get("kind") == "causal_sequence"
    )
    if is_sequence_algorithm != is_sequence_contract:
        raise HTTPException(
            status_code=422,
            detail="SEQUENCE_NEURAL_ALGORITHM_CONTRACT_MISMATCH",
        )
    if not is_sequence_algorithm:
        return None

    expected_values = {
        "version": SEQUENCE_INPUT_CONTRACT_VERSION,
        "kind": "causal_sequence",
        "layout": "BTF",
        "padding": "none",
        "gap_policy": "exact_cadence_reset",
        "normalization": "fold_local_per_base_feature",
        "label_alignment": "sequence_end_index",
    }
    if any(contract.get(key) != value for key, value in expected_values.items()):
        raise HTTPException(
            status_code=422,
            detail="ARTIFACT_SEQUENCE_CONTRACT_INVALID",
        )
    if (
        contract.get("symbol_local") is not True
        or contract.get("window_local") is not True
        or contract.get("research_only") is not True
        or contract.get("execution_allowed") is not False
    ):
        raise HTTPException(
            status_code=422,
            detail="ARTIFACT_SEQUENCE_CONTRACT_INVALID",
        )
    try:
        sequence_length = int(contract["sequence_length"])
        base_feature_count = int(contract["base_feature_count"])
        flattened_feature_count = int(contract["flattened_feature_count"])
        cadence_seconds = int(contract["cadence_seconds"])
        label_horizon_minutes = int(contract["label_horizon_minutes"])
        label_horizon_bars = int(contract["label_horizon_bars"])
        required_purge_bars = int(contract["required_purge_bars"])
        required_embargo_bars = int(contract["required_embargo_bars"])
    except (KeyError, TypeError, ValueError):
        raise HTTPException(
            status_code=422,
            detail="ARTIFACT_SEQUENCE_CONTRACT_INVALID",
        ) from None
    if (
        not 2 <= sequence_length <= 4_096
        or not 1 <= base_feature_count <= 4_096
        or flattened_feature_count != sequence_length * base_feature_count
        or not 1 <= cadence_seconds <= 86_400
        or not 1 <= label_horizon_minutes <= 10_000
        or label_horizon_bars
        != math.ceil((label_horizon_minutes * 60) / cadence_seconds)
        or required_purge_bars
        != sequence_length - 1 + label_horizon_bars
        or required_embargo_bars != required_purge_bars
    ):
        raise HTTPException(
            status_code=422,
            detail="ARTIFACT_SEQUENCE_CONTRACT_INVALID",
        )
    return contract


def _validate_sequence_model_contract(payload: dict[str, Any]) -> None:
    contract = _sequence_contract(payload)
    if contract is None:
        return
    algorithm = str(payload["algorithm"])
    model = payload["model"]
    expected_type = {
        "temporal_cnn": ("app.sequence_classifier", "TemporalConvClassifier"),
        "patchtst": ("app.patchtst_classifier", "PatchTSTLiteClassifier"),
        "causal_ssm": (
            "app.causal_ssm_classifier",
            "CausalStateSpaceClassifier",
        ),
    }[algorithm]
    if (type(model).__module__, type(model).__name__) != expected_type:
        raise HTTPException(
            status_code=422,
            detail="SEQUENCE_NEURAL_MODEL_TYPE_MISMATCH",
        )
    try:
        sequence_length = int(model.sequence_length)
        base_feature_count = int(model.feature_count)
        fitted_feature_count = int(model.n_features_in_)
    except (AttributeError, TypeError, ValueError):
        raise HTTPException(
            status_code=422,
            detail="SEQUENCE_NEURAL_MODEL_CONTRACT_INVALID",
        ) from None
    if (
        sequence_length != int(contract["sequence_length"])
        or base_feature_count != int(contract["base_feature_count"])
        or fitted_feature_count != int(contract["flattened_feature_count"])
        or getattr(model, "research_only_", None) is not True
        or getattr(model, "deployment_stage_", None) != "challenger_shadow"
        or getattr(model, "final_trade_decision_", None) is not False
    ):
        raise HTTPException(
            status_code=422,
            detail="SEQUENCE_NEURAL_MODEL_CONTRACT_INVALID",
        )


def _validate_tabm_model_contract(payload: dict[str, Any]) -> None:
    """Fail closed when a flat neural artifact loses its shadow boundary."""

    model = payload["model"]
    if (type(model).__module__, type(model).__name__) != (
        "app.neural_classifier",
        "TabMClassifier",
    ):
        raise HTTPException(
            status_code=422,
            detail="TABM_MODEL_TYPE_MISMATCH",
        )
    if (
        getattr(model, "research_only_", None) is not True
        or getattr(model, "deployment_stage_", None) != "challenger_shadow"
        or getattr(model, "final_trade_decision_", None) is not False
    ):
        raise HTTPException(
            status_code=422,
            detail="TABM_MODEL_CONTRACT_INVALID",
        )


def _native(value: Any) -> Any:
    return value.item() if hasattr(value, "item") else value


def _finite_auxiliary_json(value: Any, *, depth: int = 0) -> Any:
    """Convert bounded numpy/torch research output to finite JSON values."""

    if depth > 6:
        raise HTTPException(status_code=422, detail="AUXILIARY_PREDICTION_INVALID")
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, dict):
        if len(value) > 32:
            raise HTTPException(status_code=422, detail="AUXILIARY_PREDICTION_INVALID")
        return {
            str(key): _finite_auxiliary_json(item, depth=depth + 1)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        if len(value) > 128:
            raise HTTPException(status_code=422, detail="AUXILIARY_PREDICTION_INVALID")
        return [
            _finite_auxiliary_json(item, depth=depth + 1)
            for item in value
        ]
    value = _native(value)
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    raise HTTPException(status_code=422, detail="AUXILIARY_PREDICTION_INVALID")


def _model_auxiliary_prediction(model: Any, values: np.ndarray) -> dict[str, Any] | None:
    predictor = getattr(model, "predict_auxiliary", None)
    if not callable(predictor):
        return None
    # The runtime class also loads historical sequence artifacts. Merely
    # gaining the new method must not make those legacy artifacts fail or
    # manufacture auxiliary evidence they were never trained to produce.
    contract = getattr(model, "fast_profit_auxiliary_contract_", None)
    if contract is None:
        return None
    if (
        not isinstance(contract, dict)
        or contract.get("version") != "fast-profit-multitask-sequence-v1"
    ):
        raise HTTPException(
            status_code=422,
            detail="AUXILIARY_MODEL_CONTRACT_INVALID",
        )
    try:
        raw = predictor(values)
    except Exception as error:
        raise HTTPException(
            status_code=422,
            detail="AUXILIARY_MODEL_PREDICTION_FAILED",
        ) from error
    converted = _finite_auxiliary_json(raw)
    if not isinstance(converted, dict):
        raise HTTPException(status_code=422, detail="AUXILIARY_PREDICTION_INVALID")
    # Estimators return a batch dimension. Unwrap only values whose leading
    # dimension is exactly one; scalar contract metadata stays untouched.
    output: dict[str, Any] = {}
    for key, value in converted.items():
        output[key] = value[0] if isinstance(value, list) and len(value) == 1 else value
    return output


def _clear_artifact_cache() -> None:
    """Clear the verified-artifact LRU cache (primarily useful in tests)."""

    with _artifact_cache_lock:
        _artifact_cache.clear()


def _artifact_cache_key(
    artifact: Path,
    checksum_path: Path,
) -> tuple[ArtifactCacheKey, bool]:
    """Create an identity that changes when the artifact or checksum changes."""

    try:
        artifact_stat = artifact.stat()
    except OSError:
        raise HTTPException(status_code=404, detail="MODEL_ARTIFACT_NOT_FOUND")
    if not artifact.is_file():
        raise HTTPException(status_code=404, detail="MODEL_ARTIFACT_NOT_FOUND")

    checksum_exists = checksum_path.is_file()
    checksum_mtime_ns: int | None = None
    checksum_size: int | None = None
    if checksum_exists:
        try:
            checksum_stat = checksum_path.stat()
        except OSError:
            raise HTTPException(
                status_code=422,
                detail="MODEL_ARTIFACT_CHECKSUM_INVALID",
            ) from None
        checksum_mtime_ns = checksum_stat.st_mtime_ns
        checksum_size = checksum_stat.st_size

    return (
        (
            str(artifact),
            artifact_stat.st_mtime_ns,
            artifact_stat.st_size,
            checksum_mtime_ns,
            checksum_size,
        ),
        checksum_exists,
    )


def _verify_artifact_checksum(
    artifact: Path,
    checksum_path: Path,
    checksum_exists: bool,
) -> None:
    if checksum_exists:
        try:
            expected_hash = checksum_path.read_text(encoding="ascii").split()[0]
        except (OSError, UnicodeError, IndexError):
            raise HTTPException(
                status_code=422,
                detail="MODEL_ARTIFACT_CHECKSUM_INVALID",
            ) from None
        if (
            len(expected_hash) != 64
            or any(character not in "0123456789abcdef" for character in expected_hash)
        ):
            raise HTTPException(
                status_code=422,
                detail="MODEL_ARTIFACT_CHECKSUM_INVALID",
            )
        actual_hash = sha256(artifact.read_bytes()).hexdigest()
        if actual_hash != expected_hash:
            raise HTTPException(
                status_code=422,
                detail="MODEL_ARTIFACT_CHECKSUM_MISMATCH",
            )


def _validate_artifact_payload(
    payload: Any,
    request: PredictionRequest,
    checksum_exists: bool,
) -> dict[str, Any]:
    if not isinstance(payload, dict) or "model" not in payload:
        raise HTTPException(status_code=422, detail="MODEL_ARTIFACT_INVALID")
    if payload.get("model_version") not in (None, request.model_version):
        raise HTTPException(status_code=422, detail="MODEL_VERSION_MISMATCH")
    primary_unified = payload.get("model_type") in PRIMARY_UNIFIED_MODEL_TYPES
    if primary_unified:
        # A v7 identity one-hot is not a substitute for an instrument-local
        # estimator.  Old pooled artifacts stay registered as rejected/Shadow
        # evidence, but this prediction surface will never serve them.
        if not checksum_exists:
            raise HTTPException(
                status_code=422,
                detail="UNIFIED_PER_SYMBOL_ARTIFACT_CHECKSUM_REQUIRED",
            )
        if (
            payload.get("artifact_schema_version")
            != UNIFIED_PER_SYMBOL_ARTIFACT_SCHEMA_VERSION
            or payload.get("state_version") != UNIFIED_SYMBOL_AWARE_STATE_VERSION
            or payload.get("feature_set_version")
            != UNIFIED_SYMBOL_AWARE_STATE_VERSION
            or payload.get("per_symbol_contract_version")
            != UNIFIED_PER_SYMBOL_CONTRACT_VERSION
            or payload.get("pooled_estimator") is not False
        ):
            raise HTTPException(
                status_code=422,
                detail="UNIFIED_PER_SYMBOL_ARTIFACT_REQUIRED",
            )
        training_symbol = payload.get("training_symbol")
        expected_horizon_minutes = int(
            str(payload["model_type"])
            .removeprefix("unified_market_")
            .removesuffix("m")
        )
        if (
            not isinstance(training_symbol, str)
            or training_symbol not in UNIFIED_KNOWN_SYMBOLS
            or payload.get("symbols") != [training_symbol]
            or payload.get("horizon_minutes") != expected_horizon_minutes
        ):
            raise HTTPException(
                status_code=422,
                detail="UNIFIED_TRAINING_SYMBOL_METADATA_INVALID",
            )
        metadata = payload.get("metadata")
        per_symbol_contract = (
            metadata.get("per_symbol_contract")
            if isinstance(metadata, dict)
            else None
        )
        if (
            not isinstance(metadata, dict)
            or metadata.get("training_symbol") != training_symbol
            or metadata.get("symbols") != [training_symbol]
            or metadata.get("horizon_minutes") != expected_horizon_minutes
            or not isinstance(per_symbol_contract, dict)
            or per_symbol_contract.get("version")
            != UNIFIED_PER_SYMBOL_CONTRACT_VERSION
            or per_symbol_contract.get("training_symbol") != training_symbol
            or per_symbol_contract.get("horizon_minutes")
            != expected_horizon_minutes
            or per_symbol_contract.get("estimator_count") != 1
            or per_symbol_contract.get("pooled_estimator") is not False
        ):
            raise HTTPException(
                status_code=422,
                detail="UNIFIED_TRAINING_SYMBOL_METADATA_INVALID",
            )
        request_symbol = str(request.symbol or "").strip().upper()
        if not request_symbol:
            raise HTTPException(
                status_code=422,
                detail="UNIFIED_PREDICTION_SYMBOL_REQUIRED",
            )
        if request_symbol != training_symbol:
            raise HTTPException(
                status_code=422,
                detail="UNIFIED_PREDICTION_SYMBOL_MISMATCH",
            )
    algorithm = payload.get("algorithm")
    if algorithm in SEQUENCE_NEURAL_ALGORITHMS:
        if not checksum_exists:
            raise HTTPException(
                status_code=422,
                detail="SEQUENCE_NEURAL_ARTIFACT_CHECKSUM_REQUIRED",
            )
        expected_schema = (
            UNIFIED_PER_SYMBOL_ARTIFACT_SCHEMA_VERSION
            if primary_unified
            else 4
        )
        if payload.get("artifact_schema_version") != expected_schema:
            raise HTTPException(
                status_code=422,
                detail="SEQUENCE_NEURAL_ARTIFACT_SCHEMA_MISMATCH",
            )
        if (
            payload.get("research_only") is not True
            or payload.get("deployment_stage") != "challenger_shadow"
            or payload.get("final_trade_decision") is not False
        ):
            raise HTTPException(
                status_code=422,
                detail="SEQUENCE_NEURAL_RESEARCH_BOUNDARY_INVALID",
            )
        _validate_sequence_model_contract(payload)
    elif algorithm in FLAT_NEURAL_ALGORITHMS:
        if not checksum_exists:
            raise HTTPException(
                status_code=422,
                detail="TABM_ARTIFACT_CHECKSUM_REQUIRED",
            )
        expected_schema = (
            UNIFIED_PER_SYMBOL_ARTIFACT_SCHEMA_VERSION
            if primary_unified
            else 3
        )
        if payload.get("artifact_schema_version") != expected_schema:
            raise HTTPException(
                status_code=422,
                detail="TABM_ARTIFACT_SCHEMA_MISMATCH",
            )
        if (
            payload.get("research_only") is not True
            or payload.get("deployment_stage") != "challenger_shadow"
            or payload.get("final_trade_decision") is not False
        ):
            raise HTTPException(
                status_code=422,
                detail="TABM_RESEARCH_BOUNDARY_INVALID",
            )
        if payload.get("input_contract") is not None:
            raise HTTPException(
                status_code=422,
                detail="TABM_FLAT_INPUT_CONTRACT_INVALID",
            )
        _validate_tabm_model_contract(payload)
    elif (
        isinstance(payload.get("input_contract"), dict)
        and payload["input_contract"].get("kind") == "causal_sequence"
    ):
        raise HTTPException(
            status_code=422,
            detail="SEQUENCE_NEURAL_ALGORITHM_CONTRACT_MISMATCH",
        )
    return payload


def _load_verified_artifact(
    artifact: Path,
    checksum_path: Path,
    request: PredictionRequest,
    checksum_exists: bool,
) -> dict[str, Any]:
    _verify_artifact_checksum(artifact, checksum_path, checksum_exists)
    try:
        payload = joblib.load(artifact)
    except Exception as error:
        raise HTTPException(status_code=422, detail="MODEL_ARTIFACT_INVALID") from error
    return _validate_artifact_payload(payload, request, checksum_exists)


def _artifact(request: PredictionRequest) -> dict[str, Any]:
    artifact_root = settings.artifact_path
    artifact = (artifact_root / f"{request.model_version}.joblib").resolve()
    if artifact_root not in artifact.parents:
        raise HTTPException(status_code=404, detail="MODEL_ARTIFACT_NOT_FOUND")
    checksum_path = Path(f"{artifact}.sha256")

    with _artifact_cache_lock:
        # Calculate the fingerprint while holding the cache lock. A request
        # which waited behind another cold load must not reuse the fingerprint
        # it observed before the artifact was promoted.
        cache_key, checksum_exists = _artifact_cache_key(artifact, checksum_path)
        cached_payload = _artifact_cache.get(cache_key)
        if cached_payload is not None:
            # The cache key includes the artifact and checksum file metadata;
            # repeat only inexpensive semantic validation for this request.
            _artifact_cache.move_to_end(cache_key)
            return _validate_artifact_payload(
                cached_payload,
                request,
                checksum_exists,
            )

        # A rewritten artifact gets a new fingerprint. Drop obsolete versions
        # of the same path so frequent model promotion cannot fill the LRU.
        artifact_path = str(artifact)
        for stale_key in [key for key in _artifact_cache if key[0] == artifact_path]:
            del _artifact_cache[stale_key]

        payload = _load_verified_artifact(
            artifact,
            checksum_path,
            request,
            checksum_exists,
        )
        final_cache_key, final_checksum_exists = _artifact_cache_key(
            artifact,
            checksum_path,
        )
        if (
            final_cache_key != cache_key
            or final_checksum_exists != checksum_exists
        ):
            # Never cache or serve a payload if a deployment changed it while
            # checksum verification and deserialization were in progress.
            raise HTTPException(
                status_code=422,
                detail="MODEL_ARTIFACT_CHANGED_DURING_LOAD",
            )

        _artifact_cache[cache_key] = payload
        _artifact_cache.move_to_end(cache_key)
        while len(_artifact_cache) > ARTIFACT_CACHE_MAX_ITEMS:
            _artifact_cache.popitem(last=False)
        return payload


def _aware_timestamp(value: str, error: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (AttributeError, ValueError):
        raise HTTPException(status_code=422, detail=error) from None
    if parsed.tzinfo is None:
        raise HTTPException(status_code=422, detail=error)
    return parsed.astimezone(timezone.utc)


def _validate_sequence_envelope(request: PredictionRequest) -> None:
    flat = request.features is not None
    sequence = request.sequence_features is not None
    if flat == sequence:
        raise HTTPException(
            status_code=422,
            detail="EXACTLY_ONE_FEATURE_INPUT_REQUIRED",
        )
    if not sequence:
        return
    if request.timestamp is None:
        raise HTTPException(
            status_code=422,
            detail="SEQUENCE_DECISION_TIMESTAMP_REQUIRED",
        )
    rows = request.sequence_features or []
    try:
        values = np.asarray(rows, dtype=np.float64)
    except (TypeError, ValueError):
        raise HTTPException(
            status_code=422,
            detail="SEQUENCE_FEATURE_MATRIX_MUST_BE_RECTANGULAR",
        ) from None
    if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] < 1:
        raise HTTPException(
            status_code=422,
            detail="SEQUENCE_FEATURE_MATRIX_MUST_BE_RECTANGULAR",
        )
    if not np.isfinite(values).all():
        raise HTTPException(
            status_code=422,
            detail="FEATURES_MUST_BE_FINITE",
        )
    expected_length = len(rows)
    lineage_values = (
        request.sequence_timestamps,
        request.sequence_available_times,
        request.sequence_window_ids,
    )
    if any(value is None or len(value) != expected_length for value in lineage_values):
        raise HTTPException(
            status_code=422,
            detail="SEQUENCE_LINEAGE_LENGTH_MISMATCH",
        )
    window_ids = [str(value).strip() for value in request.sequence_window_ids or []]
    if not window_ids or any(not value for value in window_ids) or len(set(window_ids)) != 1:
        raise HTTPException(
            status_code=422,
            detail="SEQUENCE_WINDOW_BOUNDARY_MISMATCH",
        )
    timestamps = [
        _aware_timestamp(value, "INVALID_SEQUENCE_TIMESTAMP")
        for value in request.sequence_timestamps or []
    ]
    available_times = [
        _aware_timestamp(value, "INVALID_SEQUENCE_AVAILABLE_TIME")
        for value in request.sequence_available_times or []
    ]
    if any(
        available > timestamp
        for available, timestamp in zip(
            available_times,
            timestamps,
            strict=True,
        )
    ):
        raise HTTPException(
            status_code=422,
            detail="SEQUENCE_AVAILABLE_AFTER_DECISION_TIME",
        )
    deltas = [
        (right - left).total_seconds()
        for left, right in zip(timestamps, timestamps[1:])
    ]
    if not deltas or deltas[0] <= 0 or any(delta != deltas[0] for delta in deltas):
        raise HTTPException(
            status_code=422,
            detail="SEQUENCE_TIMESTAMPS_NOT_CONTIGUOUS",
        )
    decision_time = _aware_timestamp(
        request.timestamp,
        "INVALID_SEQUENCE_DECISION_TIMESTAMP",
    )
    if timestamps[-1] != decision_time:
        raise HTTPException(
            status_code=422,
            detail="SEQUENCE_END_TIMESTAMP_MISMATCH",
        )


def _validate_request(
    request: PredictionRequest, payload: dict[str, Any]
) -> tuple[np.ndarray, list[str] | None]:
    sequence_contract = _sequence_contract(payload)
    if sequence_contract is not None:
        if request.sequence_features is None or request.features is not None:
            raise HTTPException(
                status_code=422,
                detail="SEQUENCE_FEATURES_REQUIRED",
            )
        try:
            sequence_length = int(sequence_contract["sequence_length"])
            base_feature_count = int(sequence_contract["base_feature_count"])
            flattened_feature_count = int(
                sequence_contract["flattened_feature_count"]
            )
            cadence_seconds = int(sequence_contract["cadence_seconds"])
        except (KeyError, TypeError, ValueError):
            raise HTTPException(
                status_code=422,
                detail="ARTIFACT_SEQUENCE_CONTRACT_INVALID",
            ) from None
        values = np.asarray([request.sequence_features], dtype=np.float32)
        if values.shape != (1, sequence_length, base_feature_count):
            raise HTTPException(
                status_code=422,
                detail="SEQUENCE_SHAPE_MISMATCH",
            )
        if flattened_feature_count != sequence_length * base_feature_count:
            raise HTTPException(
                status_code=422,
                detail="ARTIFACT_SEQUENCE_CONTRACT_INVALID",
            )
        timestamps = [
            _aware_timestamp(value, "INVALID_SEQUENCE_TIMESTAMP")
            for value in request.sequence_timestamps or []
        ]
        if any(
            (right - left).total_seconds() != cadence_seconds
            for left, right in zip(timestamps, timestamps[1:])
        ):
            raise HTTPException(
                status_code=422,
                detail="SEQUENCE_CADENCE_MISMATCH",
            )
        request_feature_count = flattened_feature_count
        metadata_feature_count = base_feature_count
    else:
        if request.features is None or request.sequence_features is not None:
            raise HTTPException(
                status_code=422,
                detail="FLAT_FEATURES_REQUIRED",
            )
        values = np.asarray([request.features], dtype=np.float64)
        request_feature_count = len(request.features)
        metadata_feature_count = request_feature_count
    if not np.isfinite(values).all():
        raise HTTPException(status_code=422, detail="FEATURES_MUST_BE_FINITE")
    feature_count = payload.get("feature_count")
    if feature_count is not None and int(feature_count) != request_feature_count:
        raise HTTPException(status_code=422, detail="FEATURE_COUNT_MISMATCH")

    artifact_model_type = payload.get("model_type")
    if (
        request.model_type is not None
        and artifact_model_type != request.model_type
    ):
        raise HTTPException(status_code=422, detail="MODEL_TYPE_MISMATCH")

    artifact_feature_names = payload.get("feature_names")
    if artifact_feature_names is not None:
        artifact_feature_names = [str(value) for value in artifact_feature_names]
        if len(artifact_feature_names) != metadata_feature_count:
            raise HTTPException(
                status_code=422, detail="ARTIFACT_FEATURE_METADATA_INVALID"
            )
    if sequence_contract is not None and request.feature_names is None:
        raise HTTPException(
            status_code=422,
            detail="SEQUENCE_FEATURE_NAMES_REQUIRED",
        )
    if sequence_contract is not None and (
        request.feature_set_version is None
        or request.state_version is None
    ):
        raise HTTPException(
            status_code=422,
            detail="SEQUENCE_STATE_CONTRACT_REQUIRED",
        )
    if request.feature_names is not None:
        if artifact_feature_names is None:
            raise HTTPException(status_code=422, detail="FEATURE_NAMES_UNAVAILABLE")
        if request.feature_names != artifact_feature_names:
            raise HTTPException(status_code=422, detail="FEATURE_NAME_ORDER_MISMATCH")
    if payload.get("model_type") in PRIMARY_UNIFIED_MODEL_TYPES:
        training_symbol = str(payload["training_symbol"])
        if (
            artifact_feature_names is None
            or tuple(artifact_feature_names[-len(UNIFIED_IDENTITY_FEATURE_NAMES) :])
            != UNIFIED_IDENTITY_FEATURE_NAMES
        ):
            raise HTTPException(
                status_code=422,
                detail="UNIFIED_SYMBOL_IDENTITY_FEATURES_MISSING",
            )
        expected_identity = _expected_unified_identity(training_symbol)
        observed_identity = (
            values[0, :, -len(UNIFIED_IDENTITY_FEATURE_NAMES) :]
            if sequence_contract is not None
            else values[0, -len(UNIFIED_IDENTITY_FEATURE_NAMES) :]
        )
        if (
            observed_identity.shape[-1] != len(expected_identity)
            or not np.all(observed_identity == expected_identity)
        ):
            raise HTTPException(
                status_code=422,
                detail="UNIFIED_PREDICTION_SYMBOL_IDENTITY_MISMATCH",
            )
    for request_value, artifact_key, missing_error, mismatch_error in (
        (
            request.feature_set_version,
            "feature_set_version",
            "FEATURE_SET_VERSION_UNAVAILABLE",
            "FEATURE_SET_VERSION_MISMATCH",
        ),
        (
            request.state_version,
            "state_version",
            "STATE_VERSION_UNAVAILABLE",
            "STATE_VERSION_MISMATCH",
        ),
    ):
        if request_value is None:
            continue
        artifact_value = payload.get(artifact_key)
        if artifact_value is None:
            raise HTTPException(status_code=422, detail=missing_error)
        if str(artifact_value) != request_value:
            raise HTTPException(status_code=422, detail=mismatch_error)
    return values, artifact_feature_names


def _probability_labels(
    payload: dict[str, Any], model_classes: list[Any]
) -> list[Any]:
    label_classes = payload.get("label_classes")
    if not isinstance(label_classes, list):
        return [_native(value) for value in model_classes]
    output: list[Any] = []
    for encoded_class in model_classes:
        native_class = _native(encoded_class)
        try:
            output.append(label_classes[int(native_class)])
        except (TypeError, ValueError, IndexError):
            raise HTTPException(
                status_code=422, detail="ARTIFACT_LABEL_METADATA_INVALID"
            ) from None
    return output


def _apply_decision_threshold(
    probabilities: dict[str, float],
    raw_prediction: Any,
    threshold: float,
) -> tuple[Any, bool]:
    if not {"-1", "0", "1"}.issubset(probabilities):
        return raw_prediction, False
    direction = max(("-1", "1"), key=lambda label: probabilities[label])
    directional_probability = probabilities[direction]
    flat_probability = probabilities["0"]
    if directional_probability - flat_probability < threshold:
        return 0, raw_prediction != 0
    return int(direction), False


def _artifact_decision_threshold(payload: dict[str, Any]) -> float:
    """Read the artifact threshold without weakening legacy fail-closed use.

    Historical artifacts only supported non-negative abstention margins.  A
    negative value is honored solely when the new explicit signed contract is
    present; otherwise legacy clamping is preserved.
    """

    try:
        threshold = float(payload.get("decision_threshold", 0.0))
    except (TypeError, ValueError):
        raise HTTPException(
            status_code=422, detail="ARTIFACT_DECISION_THRESHOLD_INVALID"
        ) from None
    if not math.isfinite(threshold):
        raise HTTPException(
            status_code=422, detail="ARTIFACT_DECISION_THRESHOLD_INVALID"
        )

    if (
        payload.get("decision_threshold_contract")
        == SIGNED_DIRECTION_THRESHOLD_CONTRACT
    ):
        try:
            labels = {int(value) for value in payload.get("label_classes", [])}
        except (TypeError, ValueError):
            labels = set()
        if labels != {-1, 0, 1} or not -1.0 <= threshold <= 1.0:
            raise HTTPException(
                status_code=422,
                detail="ARTIFACT_DECISION_THRESHOLD_CONTRACT_INVALID",
            )
        return threshold

    return max(0.0, threshold)


def _normalize_probabilities(
    probabilities_array: np.ndarray,
) -> np.ndarray:
    if (
        probabilities_array.ndim != 1
        or not np.isfinite(probabilities_array).all()
        or np.any(probabilities_array < -1e-12)
        or np.any(probabilities_array > 1 + 1e-8)
    ):
        raise HTTPException(status_code=422, detail="MODEL_PROBABILITIES_INVALID")
    clipped = np.clip(probabilities_array, 0.0, 1.0)
    total = float(np.sum(clipped))
    if not math.isfinite(total) or total <= 0:
        raise HTTPException(status_code=422, detail="MODEL_PROBABILITIES_INVALID")
    return clipped / total


def _probability_uncertainty(
    probabilities: dict[str, float],
) -> tuple[float, float]:
    values = list(probabilities.values())
    if len(values) < 2:
        return 0.0, 1.0
    entropy = -sum(
        value * math.log(max(value, 1e-15))
        for value in values
    ) / math.log(len(values))
    ordered = sorted(values, reverse=True)
    margin = ordered[0] - ordered[1]
    return (
        min(1.0, max(0.0, entropy)),
        min(1.0, max(0.0, margin)),
    )


def _ensemble_disagreement(
    payload: dict[str, Any],
    values: np.ndarray,
) -> float | None:
    model = payload["model"]
    estimators = getattr(model, "estimators_", None)
    if not isinstance(estimators, list) or len(estimators) < 2:
        return None
    directional_scores: list[float] = []
    class_vectors: list[list[float]] = []
    for item in estimators:
        estimator = item[1] if isinstance(item, tuple) and len(item) == 2 else item
        if not callable(getattr(estimator, "predict_proba", None)):
            return None
        try:
            raw = _normalize_probabilities(
                np.asarray(estimator.predict_proba(values)[0], dtype=float)
            )
            labels = _probability_labels(
                payload,
                list(estimator.classes_),
            )
        except (AttributeError, HTTPException):
            return None
        mapped = {
            str(label): float(probability)
            for label, probability in zip(labels, raw.tolist(), strict=True)
        }
        if {"-1", "1"}.issubset(mapped):
            directional_scores.append(mapped["1"] - mapped["-1"])
        class_vectors.append(list(mapped.values()))
    if directional_scores:
        return min(1.0, float(np.std(directional_scores, ddof=0)) / 2)
    lengths = {len(item) for item in class_vectors}
    if len(lengths) != 1:
        return None
    return min(
        1.0,
        float(np.mean(np.std(np.asarray(class_vectors), axis=0))),
    )


def _ood_diagnostic(
    payload: dict[str, Any],
    values: np.ndarray,
) -> tuple[float | None, bool | None]:
    mean_values = payload.get("ood_reference_mean")
    scale_values = payload.get("ood_reference_scale")
    threshold_value = payload.get("ood_distance_threshold")
    supplied = (
        mean_values is not None,
        scale_values is not None,
        threshold_value is not None,
    )
    if not any(supplied):
        return None, None
    if not all(supplied):
        raise HTTPException(
            status_code=422,
            detail="ARTIFACT_OOD_METADATA_INCOMPLETE",
        )
    try:
        reference_mean = np.asarray(mean_values, dtype=np.float64)
        reference_scale = np.asarray(scale_values, dtype=np.float64)
        threshold = float(threshold_value)
    except (TypeError, ValueError):
        raise HTTPException(
            status_code=422,
            detail="ARTIFACT_OOD_METADATA_INVALID",
        ) from None
    if (
        reference_mean.shape != values[0].shape
        or reference_scale.shape != values[0].shape
        or not np.isfinite(reference_mean).all()
        or not np.isfinite(reference_scale).all()
        or np.any(reference_scale <= 0)
        or not math.isfinite(threshold)
        or threshold <= 0
    ):
        raise HTTPException(
            status_code=422,
            detail="ARTIFACT_OOD_METADATA_INVALID",
        )
    standardized = (values[0] - reference_mean) / reference_scale
    score = float(np.sqrt(np.mean(standardized * standardized)))
    return score, score > threshold


def _uncertainty_abstention_reasons(
    *,
    payload: dict[str, Any],
    confidence: float,
    normalized_entropy: float,
    probability_margin: float,
    ensemble_disagreement: float | None,
    out_of_distribution: bool | None,
) -> list[str]:
    reasons: list[str] = []
    thresholds = {
        "minimum_confidence": (0.0, 1.0),
        "maximum_normalized_entropy": (1.0, 1.0),
        "minimum_probability_margin": (0.0, 1.0),
        "maximum_ensemble_disagreement": (1.0, 1.0),
    }
    parsed: dict[str, float] = {}
    for key, (default, maximum) in thresholds.items():
        try:
            value = float(payload.get(key, default))
        except (TypeError, ValueError):
            raise HTTPException(
                status_code=422,
                detail=f"ARTIFACT_{key.upper()}_INVALID",
            ) from None
        if not math.isfinite(value) or not 0 <= value <= maximum:
            raise HTTPException(
                status_code=422,
                detail=f"ARTIFACT_{key.upper()}_INVALID",
            )
        parsed[key] = value
    if confidence < parsed["minimum_confidence"]:
        reasons.append("CONFIDENCE_BELOW_MINIMUM")
    if normalized_entropy > parsed["maximum_normalized_entropy"]:
        reasons.append("PREDICTIVE_ENTROPY_TOO_HIGH")
    if probability_margin < parsed["minimum_probability_margin"]:
        reasons.append("PROBABILITY_MARGIN_TOO_SMALL")
    if (
        ensemble_disagreement is not None
        and ensemble_disagreement
        > parsed["maximum_ensemble_disagreement"]
    ):
        reasons.append("ENSEMBLE_DISAGREEMENT_TOO_HIGH")
    if out_of_distribution is True:
        reasons.append("OUT_OF_DISTRIBUTION")
    return reasons


def predict(request: PredictionRequest) -> PredictionResponse:
    # Reject malformed/gapped sequence envelopes before reading or unpickling
    # an artifact. Artifact-specific shape/cadence checks follow after load.
    _validate_sequence_envelope(request)
    payload = _artifact(request)
    values, artifact_feature_names = _validate_request(request, payload)
    model = payload["model"]
    if not callable(getattr(model, "predict", None)) or not callable(
        getattr(model, "predict_proba", None)
    ):
        raise HTTPException(status_code=422, detail="MODEL_INTERFACE_INVALID")

    try:
        probabilities_array = np.asarray(model.predict_proba(values)[0], dtype=float)
        encoded_prediction = _native(model.predict(values)[0])
        model_classes = list(model.classes_)
    except Exception as error:
        raise HTTPException(status_code=422, detail="MODEL_PREDICTION_FAILED") from error
    if len(probabilities_array) != len(model_classes):
        raise HTTPException(status_code=422, detail="MODEL_PROBABILITIES_INVALID")
    probabilities_array = _normalize_probabilities(probabilities_array)

    probability_labels = _probability_labels(payload, model_classes)
    probabilities = {
        str(key): float(value)
        for key, value in zip(
            probability_labels, probabilities_array.tolist(), strict=True
        )
    }
    label_classes = payload.get("label_classes")
    if isinstance(label_classes, list):
        try:
            prediction = label_classes[int(encoded_prediction)]
        except (TypeError, ValueError, IndexError):
            raise HTTPException(
                status_code=422, detail="ARTIFACT_LABEL_METADATA_INVALID"
            ) from None
    else:
        prediction = encoded_prediction
    raw_prediction = prediction
    decision_threshold = _artifact_decision_threshold(payload)
    prediction, abstained = _apply_decision_threshold(
        probabilities,
        raw_prediction,
        decision_threshold,
    )
    normalized_entropy, probability_margin = _probability_uncertainty(
        probabilities
    )
    ensemble_disagreement = _ensemble_disagreement(
        payload,
        values,
    )
    ood_score, out_of_distribution = _ood_diagnostic(payload, values)
    raw_confidence = probabilities.get(
        str(prediction),
        max(probabilities.values()),
    )
    abstention_reasons = _uncertainty_abstention_reasons(
        payload=payload,
        confidence=raw_confidence,
        normalized_entropy=normalized_entropy,
        probability_margin=probability_margin,
        ensemble_disagreement=ensemble_disagreement,
        out_of_distribution=out_of_distribution,
    )
    if abstention_reasons:
        prediction = 0 if {"-1", "0", "1"}.issubset(probabilities) else prediction
        abstained = True
    if abstained and not abstention_reasons:
        abstention_reasons.append("DIRECTIONAL_EDGE_BELOW_THRESHOLD")

    calibration = payload.get("calibration_metrics")
    if not isinstance(calibration, dict):
        calibration = {}
    calibration = {
        **calibration,
        "method": payload.get("calibration_method", "unreported"),
        "reported": bool(calibration)
        or payload.get("calibration_method") is not None,
    }
    lineage_keys = (
        "artifact_schema_version",
        "dataset_version",
        "dataset_manifest_id",
        "feature_set_version",
        "state_version",
        "cost_model_version",
        "code_commit",
        "seed",
        "train_period",
        "validation_period",
        "test_periods",
        "input_contract",
        "training_symbol",
        "per_symbol_contract_version",
    )
    lineage = {
        key: payload[key]
        for key in lineage_keys
        if key in payload
    }
    auxiliary = _model_auxiliary_prediction(model, values)

    return PredictionResponse(
        model_version=request.model_version,
        prediction=prediction,
        confidence=probabilities.get(
            str(prediction),
            max(probabilities.values()),
        ),
        probabilities=probabilities,
        timestamp=request.timestamp or datetime.now(timezone.utc).isoformat(),
        features_used=int(np.prod(values.shape[1:])),
        model_type=payload.get("model_type"),
        algorithm=payload.get("algorithm"),
        feature_names=artifact_feature_names,
        decision_threshold=decision_threshold,
        abstained=abstained,
        abstention_reasons=abstention_reasons,
        normalized_entropy=normalized_entropy,
        probability_margin=probability_margin,
        ensemble_disagreement=ensemble_disagreement,
        ood_score=ood_score,
        out_of_distribution=out_of_distribution,
        calibration=calibration,
        lineage=lineage,
        auxiliary=auxiliary,
    )


@app.get("/health")
def health() -> dict[str, object]:
    return {
        "status": "ok",
        "artifactDir": str(settings.artifact_path),
        "artifactSchemaVersions": [1, 2, 3, 4, 5],
        "unifiedPerSymbolInference": {
            "contractVersion": UNIFIED_PER_SYMBOL_CONTRACT_VERSION,
            "artifactSchemaVersion": UNIFIED_PER_SYMBOL_ARTIFACT_SCHEMA_VERSION,
            "exactRequestSymbolMatchRequired": True,
            "pooledArtifactServingAllowed": False,
        },
        "finalTradeDecision": False,
        "neuralArtifactSupport": {
            "architectures": [
                "TabM",
                "CausalTCN",
                "patchtst_lite_v1",
                "causal_ssm_v1",
            ],
            "sequenceInputContractVersions": ["causal-sequence-v1"],
            "deploymentStage": "challenger_shadow",
            "executionAuthority": False,
        },
        "uncertaintyGating": True,
        "oodGatingWhenArtifactProvidesReference": True,
    }


@app.post("/predict/technical", response_model=PredictionResponse)
def technical(request: PredictionRequest) -> PredictionResponse:
    return predict(request)


@app.post("/predict/news-reaction", response_model=PredictionResponse)
def news_reaction(request: PredictionRequest) -> PredictionResponse:
    return predict(request)


@app.post("/predict/macro", response_model=PredictionResponse)
def macro(request: PredictionRequest) -> PredictionResponse:
    return predict(request)


@app.post("/predict/regime", response_model=PredictionResponse)
def regime(request: PredictionRequest) -> PredictionResponse:
    return predict(request)


@app.post("/predict/entry", response_model=PredictionResponse)
def entry(request: PredictionRequest) -> PredictionResponse:
    return predict(request)


@app.post("/predict/exit", response_model=PredictionResponse)
def exit(request: PredictionRequest) -> PredictionResponse:
    return predict(request)


@app.post("/predict/risk", response_model=PredictionResponse)
def risk(request: PredictionRequest) -> PredictionResponse:
    return predict(request)


@app.post("/predict/position-size", response_model=PredictionResponse)
def position_size(request: PredictionRequest) -> PredictionResponse:
    return predict(request)
