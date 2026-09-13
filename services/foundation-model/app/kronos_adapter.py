from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np


KRONOS_OHLCV_CONTRACT_VERSION = "kronos-closed-candle-ohlcv-v1"
KRONOS_FAST_PROFIT_CONTRACT_VERSION = (
    "kronos-sampled-path-first-passage-stop-first-v1"
)
KRONOS_OHLC_PROJECTION_CONTRACT_VERSION = (
    "minimal-positive-ohlc-feasible-cone-v1"
)
KRONOS_ADAPTER_MAX_CONTEXT = 512
KRONOS_ADAPTER_MAX_HORIZON = 16
KRONOS_MIN_CONTEXT = 64

_CHECKPOINTS: dict[str, dict[str, Any]] = {
    "neoquasar/kronos-mini": {
        "modelId": "NeoQuasar/Kronos-mini",
        "tokenizerId": "NeoQuasar/Kronos-Tokenizer-2k",
        "parameterCountLabel": "4.1M",
        "parameterCount": 4_100_000,
    },
    "neoquasar/kronos-small": {
        "modelId": "NeoQuasar/Kronos-small",
        "tokenizerId": "NeoQuasar/Kronos-Tokenizer-base",
        "parameterCountLabel": "24.7M",
        "parameterCount": 24_700_000,
    },
}
_TIMEFRAME_MINUTES = {
    "M1": 1,
    "M5": 5,
    "M15": 15,
    "M30": 30,
    "H1": 60,
}


@dataclass(frozen=True)
class KronosSeries:
    item: dict[str, Any]
    frame: Any
    historical_timestamps: Any
    future_timestamps: Any
    closes: np.ndarray
    transaction_cost_return: float
    fast_profit_risk_return: float


def is_kronos_model_id(model_id: str) -> bool:
    normalized = model_id.strip().lower().replace("\\", "/").rstrip("/")
    return normalized.startswith("neoquasar/kronos-")


def kronos_checkpoint_spec(model_id: str) -> dict[str, Any]:
    normalized = model_id.strip().lower().replace("\\", "/").rstrip("/")
    spec = _CHECKPOINTS.get(normalized)
    if spec is None:
        raise ValueError(
            "KRONOS_CPU_CHECKPOINT_UNSUPPORTED_USE_"
            "NeoQuasar/Kronos-mini_OR_NeoQuasar/Kronos-small"
        )
    return dict(spec)


def load_kronos_predictor(config: Any) -> tuple[Any, dict[str, Any]]:
    """Load only the official local Kronos implementation and checkpoints.

    No repository or checkpoint is downloaded here.  The caller must point
    ``KRONOS_REPOSITORY_PATH`` at a local shiyu-coder/Kronos checkout.  Requiring
    an explicit source root is intentional: ``model`` is too generic a Python
    package name to accept from an unverifiable ambient ``PYTHONPATH``.  Hugging
    Face is forced into offline mode and both checkpoints are loaded with
    ``local_files_only=True`` and ``force_download=False``.
    """

    if config.local_files_only is not True:
        raise RuntimeError("KRONOS_REQUIRES_LOCAL_FILES_ONLY_TRUE")

    spec = kronos_checkpoint_spec(config.model_id)
    tokenizer_id = config.kronos_tokenizer_id or spec["tokenizerId"]
    if tokenizer_id != spec["tokenizerId"]:
        raise ValueError(
            f"KRONOS_TOKENIZER_MISMATCH_EXPECTED:{spec['tokenizerId']}"
        )

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ.setdefault("HF_HOME", str(config.cache_dir))

    repository_path = config.kronos_repository_path
    if repository_path is None:
        raise RuntimeError(
            "KRONOS_REPOSITORY_PATH_REQUIRED_FOR_OFFICIAL_SOURCE_VERIFICATION"
        )
    inserted_path: str | None = None
    repository_path = Path(repository_path).expanduser().resolve()
    if not repository_path.is_dir():
        raise RuntimeError(
            f"KRONOS_REPOSITORY_PATH_NOT_FOUND:{repository_path}"
        )
    required_source_files = (
        repository_path / "model" / "__init__.py",
        repository_path / "model" / "kronos.py",
        repository_path / "model" / "module.py",
        repository_path / "LICENSE",
    )
    if not all(source_file.is_file() for source_file in required_source_files):
        raise RuntimeError(
            "KRONOS_REPOSITORY_PATH_INVALID_EXPECTED_"
            "model/__init__.py_model/kronos.py_model/module.py_LICENSE"
        )
    inserted_path = str(repository_path)
    sys.path.insert(0, inserted_path)

    try:
        try:
            module = import_module("model")
        except (ImportError, ModuleNotFoundError) as error:
            raise RuntimeError(
                "KRONOS_OFFICIAL_DEPENDENCY_MISSING_SET_"
                "KRONOS_REPOSITORY_PATH_TO_shiyu-coder_Kronos"
            ) from error
    finally:
        if inserted_path is not None:
            try:
                sys.path.remove(inserted_path)
            except ValueError:
                pass

    module_file_value = getattr(module, "__file__", None)
    if not module_file_value:
        raise RuntimeError("KRONOS_OFFICIAL_MODULE_SOURCE_UNVERIFIABLE")
    module_file = Path(module_file_value).resolve()
    expected_module_file = (repository_path / "model" / "__init__.py").resolve()
    if module_file != expected_module_file:
        raise RuntimeError("KRONOS_OFFICIAL_MODULE_SOURCE_MISMATCH")

    model_class = getattr(module, "Kronos", None)
    tokenizer_class = getattr(module, "KronosTokenizer", None)
    predictor_class = getattr(module, "KronosPredictor", None)
    if model_class is None or tokenizer_class is None or predictor_class is None:
        raise RuntimeError(
            "KRONOS_OFFICIAL_DEPENDENCY_INVALID_REQUIRE_"
            "Kronos_KronosTokenizer_KronosPredictor"
        )

    torch = import_module("torch")
    torch.set_num_threads(config.torch_threads)
    load_options = {
        "cache_dir": str(config.cache_dir),
        "local_files_only": True,
        "force_download": False,
    }
    try:
        tokenizer = tokenizer_class.from_pretrained(tokenizer_id, **load_options)
        model = model_class.from_pretrained(spec["modelId"], **load_options)
    except Exception as error:
        raise RuntimeError(
            f"KRONOS_CHECKPOINT_UNAVAILABLE:{spec['modelId']}:LOCAL_ONLY:"
            f"{error.__class__.__name__}"
        ) from error

    for component in (tokenizer, model):
        set_eval = getattr(component, "eval", None)
        if callable(set_eval):
            set_eval()
    predictor = predictor_class(
        model,
        tokenizer,
        device="cpu",
        max_context=KRONOS_ADAPTER_MAX_CONTEXT,
    )
    return predictor, {
        **spec,
        "tokenizerId": tokenizer_id,
        "dependencySource": str(repository_path),
    }


def _finite_vector(value: Any, name: str, expected_length: int) -> np.ndarray:
    values = np.asarray(value, dtype=np.float64)
    if (
        values.ndim != 1
        or len(values) != expected_length
        or not np.isfinite(values).all()
    ):
        raise ValueError(f"KRONOS_{name}_MUST_BE_FINITE_AND_MATCH_CONTEXT")
    return values


def _datetime_series(value: Any, name: str, expected_length: int) -> Any:
    try:
        pandas = import_module("pandas")
    except (ImportError, ModuleNotFoundError) as error:
        raise RuntimeError("KRONOS_REQUIRES_PANDAS") from error
    if not isinstance(value, list) or len(value) != expected_length:
        raise ValueError(f"KRONOS_{name}_LENGTH_MISMATCH")
    parsed = pandas.to_datetime(value, utc=True, errors="coerce")
    if parsed.isna().any():
        raise ValueError(f"KRONOS_{name}_INVALID")
    nanoseconds = np.asarray(parsed.asi8, dtype=np.int64)
    if len(nanoseconds) > 1 and np.any(np.diff(nanoseconds) <= 0):
        raise ValueError(f"KRONOS_{name}_MUST_BE_STRICTLY_ASCENDING")
    return pandas.Series(parsed)


def prepare_kronos_series(
    item: dict[str, Any],
    prediction_length: int,
) -> KronosSeries:
    if not 1 <= prediction_length <= KRONOS_ADAPTER_MAX_HORIZON:
        raise ValueError("KRONOS_PREDICTION_LENGTH_MUST_BE_BETWEEN_1_AND_16")
    contract = item.get("marketDataContract")
    if not (
        isinstance(contract, dict)
        and contract.get("version") == KRONOS_OHLCV_CONTRACT_VERSION
        and contract.get("pointInTimeSafe") is True
        and contract.get("closedCandlesOnly") is True
        and contract.get("timestampsAreBarOpen") is True
        and contract.get("noFutureTargetLeakage") is True
    ):
        raise ValueError("KRONOS_CAUSAL_OHLCV_CONTRACT_NOT_VERIFIED")
    if item.get("volumeSemantics") != "broker_tick_volume":
        raise ValueError("KRONOS_VOLUME_SEMANTICS_MUST_BE_BROKER_TICK_VOLUME")

    closes_raw = item.get("closes")
    context_length = len(closes_raw) if isinstance(closes_raw, list) else 0
    if not KRONOS_MIN_CONTEXT <= context_length <= KRONOS_ADAPTER_MAX_CONTEXT:
        raise ValueError("KRONOS_CONTEXT_LENGTH_MUST_BE_BETWEEN_64_AND_512")

    opens = _finite_vector(item.get("opens"), "OPENS", context_length)
    highs = _finite_vector(item.get("highs"), "HIGHS", context_length)
    lows = _finite_vector(item.get("lows"), "LOWS", context_length)
    closes = _finite_vector(closes_raw, "CLOSES", context_length)
    volumes = _finite_vector(item.get("volumes"), "VOLUMES", context_length)
    if (
        np.any(opens <= 0)
        or np.any(highs <= 0)
        or np.any(lows <= 0)
        or np.any(closes <= 0)
    ):
        raise ValueError("KRONOS_OHLC_MUST_BE_POSITIVE")
    if np.any(volumes < 0):
        raise ValueError("KRONOS_VOLUME_MUST_BE_NON_NEGATIVE")
    if (
        np.any(highs < np.maximum(opens, closes))
        or np.any(lows > np.minimum(opens, closes))
        or np.any(highs < lows)
    ):
        raise ValueError("KRONOS_INVALID_OHLC_GEOMETRY")

    historical_timestamps = _datetime_series(
        item.get("timestamps"), "HISTORICAL_TIMESTAMPS", context_length
    )
    future_timestamps = _datetime_series(
        item.get("futureTimestamps"),
        "FUTURE_TIMESTAMPS",
        prediction_length,
    )

    timeframe = str(item.get("timeframe", "")).upper()
    interval_minutes = _TIMEFRAME_MINUTES.get(timeframe)
    if interval_minutes is None:
        raise ValueError("KRONOS_UNSUPPORTED_TIMEFRAME_USE_M1_M5_M15_M30_OR_H1")
    pandas = import_module("pandas")
    interval = pandas.Timedelta(minutes=interval_minutes)
    decision = pandas.to_datetime(item.get("timestamp"), utc=True, errors="coerce")
    if pandas.isna(decision):
        raise ValueError("KRONOS_DECISION_TIMESTAMP_INVALID")
    expected_decision = historical_timestamps.iloc[-1] + interval
    if decision != expected_decision:
        raise ValueError("KRONOS_DECISION_TIMESTAMP_MUST_FOLLOW_LAST_CLOSED_BAR")
    if historical_timestamps.iloc[-1] >= decision:
        raise ValueError("KRONOS_HISTORICAL_TIMESTAMP_NOT_CAUSAL")
    expected_future = pandas.date_range(
        start=decision,
        periods=prediction_length,
        freq=interval,
    )
    actual_future = pandas.DatetimeIndex(future_timestamps)
    if not actual_future.equals(expected_future):
        raise ValueError("KRONOS_FUTURE_TIMESTAMPS_MUST_MATCH_HORIZON")

    transaction_cost_return = float(item.get("transactionCostReturn", 0.0))
    risk_return = float(item.get("fastProfitRiskReturn", 0.0))
    if (
        not math_is_finite_non_negative(transaction_cost_return)
        or not np.isfinite(risk_return)
        or risk_return <= 0
    ):
        raise ValueError("KRONOS_COST_AND_FAST_PROFIT_RISK_MUST_BE_VALID")

    frame = pandas.DataFrame(
        {
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": volumes,
        }
    )
    return KronosSeries(
        item=item,
        frame=frame,
        historical_timestamps=historical_timestamps,
        future_timestamps=future_timestamps,
        closes=closes,
        transaction_cost_return=transaction_cost_return,
        fast_profit_risk_return=risk_return,
    )


def math_is_finite_non_negative(value: float) -> bool:
    return bool(np.isfinite(value) and value >= 0)


def _prediction_path(
    frame: Any,
    series: KronosSeries,
    horizon: int,
) -> tuple[np.ndarray, bool]:
    required = ["open", "high", "low", "close"]
    if not hasattr(frame, "columns") or any(column not in frame.columns for column in required):
        raise ValueError("KRONOS_PREDICTION_MISSING_OHLC")
    values = np.asarray(frame[required], dtype=np.float64)
    if values.shape != (horizon, 4) or not np.isfinite(values).all():
        raise ValueError("KRONOS_PREDICTION_OHLC_SHAPE_OR_FINITE_INVALID")
    # Kronos forecasts the four price channels independently and therefore
    # does not guarantee candle geometry.  Preserve its open/close forecast,
    # reject non-positive prices, and project only high/low to the nearest
    # feasible candle cone.  This deterministic post-processing is exposed in
    # result metadata; it is never hidden as an untouched model sample.
    if np.any(values <= 0):
        raise ValueError("KRONOS_PREDICTION_OHLC_NON_POSITIVE")
    projected = values.copy()
    opens = projected[:, 0]
    closes = projected[:, 3]
    projected[:, 1] = np.maximum.reduce(
        [projected[:, 1], opens, closes]
    )
    projected[:, 2] = np.minimum.reduce(
        [projected[:, 2], opens, closes]
    )
    was_projected = not np.array_equal(projected, values)
    if (
        np.any(projected[:, 1] < np.maximum(opens, closes))
        or np.any(projected[:, 2] > np.minimum(opens, closes))
        or np.any(projected[:, 1] < projected[:, 2])
    ):
        raise ValueError("KRONOS_PREDICTION_OHLC_PROJECTION_FAILED")
    try:
        pandas = import_module("pandas")
        predicted_index = pandas.to_datetime(frame.index, utc=True, errors="coerce")
        expected_index = pandas.DatetimeIndex(series.future_timestamps)
        if predicted_index.isna().any() or not predicted_index.equals(expected_index):
            raise ValueError("KRONOS_PREDICTION_TIMESTAMP_MISMATCH")
    except AttributeError as error:
        raise ValueError("KRONOS_PREDICTION_TIMESTAMP_INVALID") from error
    return projected, was_projected


def _sample_paths(
    predictor: Any,
    prepared: list[KronosSeries],
    *,
    prediction_length: int,
    sample_paths: int,
    temperature: float,
    top_p: float,
) -> tuple[
    list[list[np.ndarray]],
    list[int],
    list[int],
    list[dict[str, int]],
]:
    paths: list[list[np.ndarray]] = [[] for _ in prepared]
    rejected = [0 for _ in prepared]
    projected = [0 for _ in prepared]
    rejection_reasons: list[dict[str, int]] = [{} for _ in prepared]
    use_batch = (
        callable(getattr(predictor, "predict_batch", None))
        and len({len(item.closes) for item in prepared}) == 1
    )
    for _ in range(sample_paths):
        if use_batch:
            raw_frames = predictor.predict_batch(
                [item.frame for item in prepared],
                [item.historical_timestamps for item in prepared],
                [item.future_timestamps for item in prepared],
                pred_len=prediction_length,
                T=temperature,
                top_k=0,
                top_p=top_p,
                sample_count=1,
                verbose=False,
            )
            if not isinstance(raw_frames, (list, tuple)) or len(raw_frames) != len(prepared):
                raise ValueError("KRONOS_PREDICTION_BATCH_MISMATCH")
        else:
            raw_frames = [
                predictor.predict(
                    item.frame,
                    item.historical_timestamps,
                    item.future_timestamps,
                    pred_len=prediction_length,
                    T=temperature,
                    top_k=0,
                    top_p=top_p,
                    sample_count=1,
                    verbose=False,
                )
                for item in prepared
            ]
        for index, (raw_frame, item) in enumerate(zip(raw_frames, prepared, strict=True)):
            try:
                path, was_projected = _prediction_path(
                    raw_frame,
                    item,
                    prediction_length,
                )
                paths[index].append(path)
                if was_projected:
                    projected[index] += 1
            except ValueError as error:
                rejected[index] += 1
                reason = str(error).split(":", maxsplit=1)[0]
                rejection_reasons[index][reason] = (
                    rejection_reasons[index].get(reason, 0) + 1
                )
    minimum_valid = min(3, sample_paths)
    if any(len(item_paths) < minimum_valid for item_paths in paths):
        failures = []
        for index, item_paths in enumerate(paths):
            if len(item_paths) >= minimum_valid:
                continue
            symbol = str(prepared[index].item.get("symbol", "UNKNOWN")).upper()
            reasons = ",".join(
                f"{reason}={count}"
                for reason, count in sorted(rejection_reasons[index].items())
            ) or "UNKNOWN=0"
            failures.append(
                f"{symbol}:valid={len(item_paths)}:rejected={rejected[index]}:"
                f"reasons={reasons}"
            )
        raise RuntimeError(
            "KRONOS_INSUFFICIENT_VALID_SAMPLED_PATHS_AFTER_OHLC_VALIDATION:"
            + "|".join(failures)
        )
    return paths, rejected, projected, rejection_reasons


def _direction_probabilities(
    final_returns: np.ndarray,
    edge_return: float,
) -> dict[str, float]:
    count = float(len(final_returns))
    return {
        "-1": float(np.count_nonzero(final_returns < -edge_return) / count),
        "0": float(np.count_nonzero(np.abs(final_returns) <= edge_return) / count),
        "1": float(np.count_nonzero(final_returns > edge_return) / count),
    }


def _fast_profit_side(
    paths: np.ndarray,
    *,
    last_close: float,
    risk_return: float,
    side: str,
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    path_count, horizon, _ = paths.shape
    for reward_multiple in (1.0, 1.5, 2.0):
        if side == "buy":
            target = last_close * (1.0 + reward_multiple * risk_return)
            stop = last_close * (1.0 - risk_return)
        else:
            target = last_close * (1.0 - reward_multiple * risk_return)
            stop = last_close * (1.0 + risk_return)
        targets: list[int] = []
        stops = 0
        for path in paths:
            outcome = "unresolved"
            target_bar = 0
            for bar, (_, high, low, _) in enumerate(path, start=1):
                # OHLC has no intrabar ordering.  When both barriers are touched
                # in one bar, the audit deliberately books the stop first.
                stop_hit = low <= stop if side == "buy" else high >= stop
                target_hit = high >= target if side == "buy" else low <= target
                if stop_hit:
                    outcome = "stop"
                    break
                if target_hit:
                    outcome = "target"
                    target_bar = bar
                    break
            if outcome == "target":
                targets.append(target_bar)
            elif outcome == "stop":
                stops += 1
        by_bar_cdf = [
            float(sum(target_bar <= bar for target_bar in targets) / path_count)
            for bar in range(1, horizon + 1)
        ]
        target_count = len(targets)
        unresolved = path_count - target_count - stops
        output[f"{reward_multiple:g}R"] = {
            "targetBeforeStopProbability": float(target_count / path_count),
            "stopBeforeTargetProbability": float(stops / path_count),
            "unresolvedProbability": float(unresolved / path_count),
            "targetByBarCdf": by_bar_cdf,
            "medianBarsToTargetConditional": (
                float(np.median(targets)) if targets else None
            ),
        }
    return output


def _kronos_result(
    item: KronosSeries,
    paths: list[np.ndarray],
    rejected_paths: int,
    projected_paths: int,
    rejection_reasons: dict[str, int],
    *,
    prediction_length: int,
    minimum_edge_return: float,
    minimum_direction_probability: float,
    requested_paths: int,
) -> dict[str, Any]:
    path_array = np.stack(paths, axis=0)
    last_close = float(item.closes[-1])
    close_returns = path_array[:, :, 3] / last_close - 1.0
    high_returns = path_array[:, :, 1] / last_close - 1.0
    low_returns = path_array[:, :, 2] / last_close - 1.0
    final_returns = close_returns[:, -1]
    edge_return = max(minimum_edge_return, item.transaction_cost_return)
    probabilities = _direction_probabilities(final_returns, edge_return)
    best_label = max(probabilities, key=probabilities.get)
    confidence = probabilities[best_label]
    prediction = (
        int(best_label)
        if best_label != "0" and confidence >= minimum_direction_probability
        else 0
    )
    risk_return = max(
        item.fast_profit_risk_return,
        item.transaction_cost_return * 2.0,
        minimum_edge_return,
    )
    final_q10, final_median, final_q90 = np.quantile(
        final_returns, [0.1, 0.5, 0.9]
    )
    per_bar = []
    for index in range(prediction_length):
        q10, median, q90 = np.quantile(close_returns[:, index], [0.1, 0.5, 0.9])
        per_bar.append(
            {
                "bar": index + 1,
                "closeReturnQ10": float(q10),
                "closeReturnMedian": float(median),
                "closeReturnQ90": float(q90),
                "highReturnQ90": float(np.quantile(high_returns[:, index], 0.9)),
                "lowReturnQ10": float(np.quantile(low_returns[:, index], 0.1)),
            }
        )
    return {
        "symbol": str(item.item.get("symbol", "")).upper(),
        "timeframe": str(item.item.get("timeframe", "M15")).upper(),
        "timestamp": item.item.get("timestamp"),
        "prediction": prediction,
        "confidence": float(
            probabilities[str(prediction)]
            if str(prediction) in probabilities
            else probabilities["0"]
        ),
        "probabilities": probabilities,
        "probabilityMethod": "empirical_independent_sampled_ohlc_paths",
        "expectedReturn": float(np.mean(final_returns)),
        "medianReturn": float(final_median),
        "lowerReturn": float(final_q10),
        "upperReturn": float(final_q90),
        "edgeReturn": float(edge_return),
        "predictionLength": prediction_length,
        "contextLength": int(len(item.closes)),
        "ohlcvUsed": True,
        "volumeSemantics": "broker_tick_volume",
        "pathDistribution": {
            "requestedPathCount": requested_paths,
            "validPathCount": len(paths),
            "projectedOhlcPathCount": projected_paths,
            "rejectedInvalidOhlcPathCount": rejected_paths,
            "rejectionReasons": rejection_reasons,
            "ohlcConsistencyPolicy": {
                "version": KRONOS_OHLC_PROJECTION_CONTRACT_VERSION,
                "openCloseChanged": False,
                "highLowProjected": True,
                "nonPositivePricePolicy": "reject_path",
            },
            "finalReturn": {
                "mean": float(np.mean(final_returns)),
                "q10": float(final_q10),
                "median": float(final_median),
                "q90": float(final_q90),
            },
            "perBar": per_bar,
        },
        "fastProfitAudit": {
            "contractVersion": KRONOS_FAST_PROFIT_CONTRACT_VERSION,
            "researchOnly": True,
            "executionAllowed": False,
            "intrabarAmbiguityPolicy": "stop_first",
            "riskReturn": float(risk_return),
            "riskSource": "closed_candle_atr_or_cost_floor_from_worker",
            "buy": _fast_profit_side(
                path_array,
                last_close=last_close,
                risk_return=risk_return,
                side="buy",
            ),
            "sell": _fast_profit_side(
                path_array,
                last_close=last_close,
                risk_return=risk_return,
                side="sell",
            ),
        },
    }


def forecast_kronos_batch(
    payload: dict[str, Any],
    config: Any,
    series: list[dict[str, Any]],
    prediction_length: int,
) -> dict[str, Any]:
    del payload  # All Kronos inputs are scoped to each causally attested series.
    if not 1 <= prediction_length <= KRONOS_ADAPTER_MAX_HORIZON:
        raise ValueError("KRONOS_PREDICTION_LENGTH_MUST_BE_BETWEEN_1_AND_16")
    prepared = [prepare_kronos_series(item, prediction_length) for item in series]
    predictor, checkpoint = load_kronos_predictor(config)
    paths, rejected, projected, rejection_reasons = _sample_paths(
        predictor,
        prepared,
        prediction_length=prediction_length,
        sample_paths=config.kronos_sample_paths,
        temperature=config.kronos_temperature,
        top_p=config.kronos_top_p,
    )
    results = [
        _kronos_result(
            item,
            item_paths,
            rejected[index],
            projected[index],
            rejection_reasons[index],
            prediction_length=prediction_length,
            minimum_edge_return=config.minimum_edge_return,
            minimum_direction_probability=config.min_direction_probability,
            requested_paths=config.kronos_sample_paths,
        )
        for index, (item, item_paths) in enumerate(zip(prepared, paths, strict=True))
    ]
    return {
        "modelVersion": f"{checkpoint['modelId']}@official-local-kronos",
        "modelProvider": "neoquasar_shiyu_coder",
        "modelFamily": "kronos_financial_kline",
        "checkpointFamily": "kronos_financial_foundation_model",
        "checkpointId": checkpoint["modelId"],
        "checkpointLoadPolicy": {
            "localFilesOnly": True,
            "forceDownload": False,
            "automaticDownload": False,
        },
        "pipelineClass": predictor.__class__.__name__,
        "package": {
            "name": "shiyu-coder/Kronos",
            "version": "official_repository_checkout",
            "source": checkpoint["dependencySource"],
        },
        "runtime": {
            "framework": "pytorch",
            "device": "cpu",
            "torchThreads": config.torch_threads,
            "samplePathCount": config.kronos_sample_paths,
            "temperature": config.kronos_temperature,
            "topP": config.kronos_top_p,
        },
        "architectureMetadata": {
            "parameterCountLabel": checkpoint["parameterCountLabel"],
            "parameterCount": checkpoint["parameterCount"],
            "tokenizerId": checkpoint["tokenizerId"],
            "adapterContextLimit": KRONOS_ADAPTER_MAX_CONTEXT,
            "adapterHorizonLimit": KRONOS_ADAPTER_MAX_HORIZON,
        },
        "quantileMetadata": {
            "available": True,
            "source": "empirical_independent_sampled_ohlc_paths",
            "levels": [0.1, 0.5, 0.9],
        },
        "modelType": "pretrained_foundation_forecast",
        "researchOnly": True,
        "executionAllowed": False,
        "shadowOnly": True,
        "signalScope": "shadow_forecast_only",
        "license": "MIT",
        "covariatesUsed": False,
        "covariateStatus": {
            "requested": False,
            "used": False,
            "mode": "causal_ohlcv_timestamp",
            "contractVersion": KRONOS_OHLCV_CONTRACT_VERSION,
            "contractVerified": True,
            "fallbackReason": None,
        },
        "checkpointEvidencePolicy": (
            "forward_after_checkpoint_release_or_verified_training_corpus_non_overlap"
        ),
        "results": results,
    }
