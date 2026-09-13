from __future__ import annotations

import math
import os
from dataclasses import dataclass
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np

from .kronos_adapter import forecast_kronos_batch, is_kronos_model_id


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
DEFAULT_FOUNDATION_MODEL_ID = "amazon/chronos-bolt-tiny"
TIMESFM_2P5_CHECKPOINT = "google/timesfm-2.5-200m-pytorch"
TIMESFM_CAUSAL_CONTRACT_VERSION = "timesfm-xreg-causal-v1"
TIMESFM_ADAPTER_MAX_CONTEXT = 2048
TIMESFM_ADAPTER_MAX_HORIZON = 32


def _validated_model_revision(value: str | None) -> str | None:
    revision = (value or "").strip()
    if not revision:
        return None
    if len(revision) != 40 or any(
        character not in "0123456789abcdefABCDEF" for character in revision
    ):
        raise ValueError("FOUNDATION_MODEL_REVISION_MUST_BE_EMPTY_OR_40_HEX")
    return revision.lower()


@dataclass(frozen=True)
class ForecastConfig:
    provider: str
    model_id: str
    cache_dir: Path
    local_files_only: bool
    min_direction_probability: float
    minimum_edge_return: float
    torch_threads: int
    revision: str | None = None
    kronos_repository_path: Path | None = None
    kronos_tokenizer_id: str | None = None
    kronos_sample_paths: int = 5
    kronos_temperature: float = 1.0
    kronos_top_p: float = 0.9

    @classmethod
    def from_environment(cls) -> "ForecastConfig":
        revision = _validated_model_revision(
            os.getenv("FOUNDATION_MODEL_REVISION")
        )
        cache_value = os.getenv(
            "FOUNDATION_MODEL_CACHE_DIR",
            "./storage/models/huggingface",
        )
        cache_dir = Path(cache_value)
        if not cache_dir.is_absolute():
            cache_dir = PROJECT_ROOT / cache_dir
        cache_dir.mkdir(parents=True, exist_ok=True)
        repository_value = os.getenv("KRONOS_REPOSITORY_PATH", "").strip()
        repository_path = Path(repository_value).expanduser() if repository_value else None
        if repository_path is not None and not repository_path.is_absolute():
            repository_path = PROJECT_ROOT / repository_path
        return cls(
            provider=os.getenv("FOUNDATION_MODEL_PROVIDER", "auto"),
            model_id=os.getenv(
                "FOUNDATION_MODEL_ID",
                DEFAULT_FOUNDATION_MODEL_ID,
            ),
            cache_dir=cache_dir.resolve(),
            local_files_only=os.getenv(
                "FOUNDATION_MODEL_LOCAL_FILES_ONLY",
                "true",
            ).lower()
            == "true",
            min_direction_probability=float(
                os.getenv("FOUNDATION_MODEL_MIN_DIRECTION_PROBABILITY", "0.55")
            ),
            minimum_edge_return=float(
                os.getenv("FOUNDATION_MODEL_MIN_EDGE_RETURN", "0.00005")
            ),
            torch_threads=max(
                1,
                min(4, int(os.getenv("FOUNDATION_MODEL_TORCH_THREADS", "2"))),
            ),
            revision=revision,
            kronos_repository_path=(
                repository_path.resolve() if repository_path is not None else None
            ),
            kronos_tokenizer_id=(
                os.getenv("KRONOS_TOKENIZER_ID", "").strip() or None
            ),
            kronos_sample_paths=max(
                3,
                min(16, int(os.getenv("KRONOS_SAMPLE_PATHS", "5"))),
            ),
            kronos_temperature=max(
                0.1,
                min(2.0, float(os.getenv("KRONOS_TEMPERATURE", "1.0"))),
            ),
            kronos_top_p=max(
                0.1,
                min(1.0, float(os.getenv("KRONOS_TOP_P", "0.9"))),
            ),
        )


def _validate_closes(values: list[float]) -> np.ndarray:
    closes = np.asarray(values, dtype=np.float64)
    if closes.ndim != 1 or not 64 <= len(closes) <= 2048:
        raise ValueError("CLOSE_CONTEXT_LENGTH_MUST_BE_BETWEEN_64_AND_2048")
    if not np.isfinite(closes).all() or np.any(closes <= 0):
        raise ValueError("CLOSES_MUST_BE_POSITIVE_AND_FINITE")
    return closes


def _cdf_from_quantiles(
    value: float,
    quantile_values: np.ndarray,
    quantile_levels: list[float],
) -> float:
    values = np.asarray(quantile_values, dtype=np.float64)
    levels = np.asarray(quantile_levels, dtype=np.float64)
    order = np.argsort(values, kind="stable")
    values = values[order]
    levels = levels[order]
    if value <= values[0]:
        scale = max(abs(values[0]), 1e-9)
        return float(max(0.0, levels[0] * math.exp((value - values[0]) / scale)))
    if value >= values[-1]:
        scale = max(abs(values[-1]), 1e-9)
        tail = (1.0 - levels[-1]) * math.exp(-(value - values[-1]) / scale)
        return float(min(1.0, 1.0 - tail))
    return float(np.interp(value, values, levels))


def _category_probabilities(
    quantile_returns: np.ndarray,
    quantile_levels: list[float],
    edge_return: float,
) -> dict[str, float]:
    down = _cdf_from_quantiles(
        -edge_return,
        quantile_returns,
        quantile_levels,
    )
    up = 1.0 - _cdf_from_quantiles(
        edge_return,
        quantile_returns,
        quantile_levels,
    )
    no_trade = max(0.0, 1.0 - down - up)
    total = max(down + up + no_trade, 1e-12)
    return {
        "-1": float(down / total),
        "0": float(no_trade / total),
        "1": float(up / total),
    }


def _pipeline_family(model_id: str) -> str:
    normalized = model_id.strip().lower().rstrip("/")
    model_name = normalized.rsplit("/", 1)[-1]
    if model_name == "chronos-2" or model_name.startswith("chronos-2-"):
        return "chronos_2"
    if model_name.startswith("chronos-bolt"):
        return "chronos_bolt"
    raise ValueError(
        "UNSUPPORTED_CHRONOS_MODEL_ID_USE_AMAZON_CHRONOS_2_OR_CHRONOS_BOLT"
    )


def _provider_family(model_id: str, provider: str = "auto") -> str:
    normalized_provider = provider.strip().lower().replace("-", "_")
    if normalized_provider in {"chronos", "amazon_chronos"}:
        return _pipeline_family(model_id)
    if normalized_provider in {"timesfm", "google_timesfm"}:
        return "timesfm_2_5"
    if normalized_provider in {"kronos", "neoquasar_kronos"}:
        return "kronos_financial_kline"
    if normalized_provider != "auto":
        raise ValueError(
            "UNSUPPORTED_FOUNDATION_MODEL_PROVIDER_USE_"
            "AUTO_CHRONOS_TIMESFM_OR_KRONOS"
        )

    normalized_model_id = model_id.strip().lower().replace("\\", "/").rstrip("/")
    model_name = normalized_model_id.rsplit("/", 1)[-1]
    if model_name == "timesfm-2.5-200m-pytorch":
        return "timesfm_2_5"
    if is_kronos_model_id(model_id):
        return "kronos_financial_kline"
    return _pipeline_family(model_id)


def _package_version(package_name: str) -> str:
    try:
        return version(package_name)
    except PackageNotFoundError:
        return "unknown"


def _chronos_package_version() -> str:
    return _package_version("chronos-forecasting")


def _load_pipeline(config: ForecastConfig) -> tuple[str, Any]:
    os.environ.setdefault("HF_HOME", str(config.cache_dir))
    import torch

    torch.set_num_threads(config.torch_threads)
    family = _pipeline_family(config.model_id)
    if family == "chronos_2":
        from chronos import Chronos2Pipeline

        pipeline_class = Chronos2Pipeline
    else:
        from chronos import ChronosBoltPipeline

        pipeline_class = ChronosBoltPipeline
    load_options: dict[str, Any] = {
        "device_map": "cpu",
        "dtype": torch.float32,
        "cache_dir": str(config.cache_dir),
        "local_files_only": config.local_files_only,
    }
    if config.revision is not None:
        load_options["revision"] = config.revision
    pipeline = pipeline_class.from_pretrained(config.model_id, **load_options)
    return family, pipeline


def _load_timesfm_pipeline(
    config: ForecastConfig,
    *,
    enable_covariates: bool,
    batch_size: int,
) -> Any:
    """Lazy-load the optional TimesFM 2.5 PyTorch provider.

    ``local_files_only`` is forwarded to Hugging Face and ``force_download`` is
    always disabled.  Consequently, the default service policy never causes a
    model download.
    """

    os.environ.setdefault("HF_HOME", str(config.cache_dir))
    try:
        timesfm = import_module("timesfm")
    except (ImportError, ModuleNotFoundError) as error:
        raise RuntimeError(
            "TIMESFM_OPTIONAL_DEPENDENCY_MISSING_INSTALL_"
            "services/foundation-model/requirements-timesfm.txt"
        ) from error
    torch = import_module("torch")
    torch.set_num_threads(config.torch_threads)

    model_class = getattr(timesfm, "TimesFM_2p5_200M_torch", None)
    forecast_config_class = getattr(timesfm, "ForecastConfig", None)
    if model_class is None or forecast_config_class is None:
        raise RuntimeError(
            "TIMESFM_2_5_TORCH_BACKEND_UNAVAILABLE_REQUIRE_timesfm_2_0_2_OR_NEWER"
        )

    try:
        load_options: dict[str, Any] = {
            "cache_dir": str(config.cache_dir),
            "local_files_only": config.local_files_only,
            "force_download": False,
            "torch_compile": False,
        }
        if config.revision is not None:
            load_options["revision"] = config.revision
        pipeline = model_class.from_pretrained(config.model_id, **load_options)
    except Exception as error:
        mode = "LOCAL_ONLY" if config.local_files_only else "REMOTE_ALLOWED"
        raise RuntimeError(
            f"TIMESFM_CHECKPOINT_UNAVAILABLE:{config.model_id}:{mode}:"
            f"{error.__class__.__name__}"
        ) from error

    compile_config = forecast_config_class(
        max_context=TIMESFM_ADAPTER_MAX_CONTEXT,
        max_horizon=TIMESFM_ADAPTER_MAX_HORIZON,
        normalize_inputs=True,
        per_core_batch_size=max(1, min(batch_size, 20)),
        use_continuous_quantile_head=True,
        force_flip_invariance=True,
        # Contexts are log prices and may legitimately be negative.
        infer_is_positive=False,
        fix_quantile_crossing=True,
        return_backcast=enable_covariates,
    )
    pipeline.compile(compile_config)
    return pipeline


def _timesfm_runtime_metadata(pipeline: Any, config: ForecastConfig) -> dict[str, Any]:
    inner_model = getattr(pipeline, "model", None)
    device = str(getattr(inner_model, "device", "unknown"))
    dtype = "unknown"
    parameters = getattr(inner_model, "parameters", None)
    if callable(parameters):
        try:
            dtype = str(next(iter(parameters())).dtype).replace("torch.", "")
        except (AttributeError, StopIteration, TypeError):
            pass
    return {
        "framework": "pytorch",
        "device": device,
        "dtype": dtype,
        "torchCompile": bool(getattr(pipeline, "torch_compile", False)),
        "torchThreads": config.torch_threads,
    }


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    return np.asarray(value, dtype=np.float64)


def _normalize_quantile_outputs(
    quantiles: Any,
    mean: Any,
    *,
    family: str,
    expected_batch: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize Chronos-Bolt and Chronos-2 output shapes to ``B,H,Q``/``B,H``.

    Chronos-Bolt returns a pair of batched tensors.  Chronos-2 returns lists
    where each item is ``V,H,Q`` and ``V,H``.  This adapter intentionally
    accepts only one target variate per request item until the worker sends a
    point-in-time-safe multivariate/covariate contract.
    """

    if family == "chronos_2":
        if not isinstance(quantiles, (list, tuple)) or not isinstance(
            mean, (list, tuple)
        ):
            raise ValueError("CHRONOS_2_OUTPUT_MUST_BE_A_LIST")
        if len(quantiles) != expected_batch or len(mean) != expected_batch:
            raise ValueError("FOUNDATION_OUTPUT_BATCH_MISMATCH")
        quantile_items: list[np.ndarray] = []
        mean_items: list[np.ndarray] = []
        for quantile_item, mean_item in zip(quantiles, mean, strict=True):
            quantile_value = _to_numpy(quantile_item)
            mean_value = _to_numpy(mean_item)
            if quantile_value.ndim != 3 or quantile_value.shape[0] != 1:
                raise ValueError("CHRONOS_2_REQUIRES_ONE_TARGET_VARIATE")
            if mean_value.ndim != 2 or mean_value.shape[0] != 1:
                raise ValueError("CHRONOS_2_MEAN_REQUIRES_ONE_TARGET_VARIATE")
            quantile_items.append(quantile_value[0])
            mean_items.append(mean_value[0])
        quantile_array = np.stack(quantile_items, axis=0)
        mean_array = np.stack(mean_items, axis=0)
    else:
        quantile_array = _to_numpy(quantiles)
        mean_array = _to_numpy(mean)

    if (
        quantile_array.ndim != 3
        or mean_array.ndim != 2
        or quantile_array.shape[0] != expected_batch
        or mean_array.shape[0] != expected_batch
        or quantile_array.shape[:2] != mean_array.shape
        or quantile_array.shape[2] != len(DEFAULT_QUANTILES)
    ):
        raise ValueError("INVALID_FOUNDATION_FORECAST_OUTPUT_SHAPE")
    if not np.isfinite(quantile_array).all() or not np.isfinite(mean_array).all():
        raise ValueError("NON_FINITE_FOUNDATION_FORECAST")
    return quantile_array, mean_array


def _normalize_timesfm_outputs(
    point_forecast: Any,
    quantile_forecast: Any,
    *,
    expected_batch: int,
    prediction_length: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize TimesFM's ``mean,q10..q90`` channels to ``q10..q90``/mean."""

    point_array = _to_numpy(point_forecast)
    full_quantile_array = _to_numpy(quantile_forecast)
    if (
        point_array.ndim != 2
        or full_quantile_array.ndim != 3
        or point_array.shape[0] != expected_batch
        or full_quantile_array.shape[0] != expected_batch
        or point_array.shape[1] < prediction_length
        or full_quantile_array.shape[1] < prediction_length
        or full_quantile_array.shape[2] != len(DEFAULT_QUANTILES) + 1
    ):
        raise ValueError("INVALID_TIMESFM_FORECAST_OUTPUT_SHAPE")

    point_array = point_array[:, :prediction_length]
    full_quantile_array = full_quantile_array[:, :prediction_length, :]
    if not np.isfinite(point_array).all() or not np.isfinite(
        full_quantile_array
    ).all():
        raise ValueError("NON_FINITE_TIMESFM_FORECAST")

    # TimesFM 2.5 channel zero is the mean.  Channels one through nine are
    # q10..q90; point_forecast is the median and is validated above.
    mean_array = full_quantile_array[:, :, 0]
    quantile_array = full_quantile_array[:, :, 1:]
    return quantile_array, mean_array


def _causal_covariate_contract_verified(payload: dict[str, Any]) -> bool:
    contract = payload.get("causalCovariateContract")
    return bool(
        isinstance(contract, dict)
        and contract.get("version") == TIMESFM_CAUSAL_CONTRACT_VERSION
        and contract.get("pointInTimeSafe") is True
        and contract.get("futureValuesKnownAtDecisionTime") is True
        and contract.get("noFutureTargetLeakage") is True
    )


def _validate_covariate_name(name: Any) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("COVARIATE_NAME_MUST_BE_A_NON_EMPTY_STRING")
    return name.strip()


def _prepare_dynamic_numerical_covariates(
    value: Any,
    *,
    context_lengths: list[int],
    prediction_length: int,
) -> dict[str, list[np.ndarray]] | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("DYNAMIC_NUMERICAL_COVARIATES_MUST_BE_AN_OBJECT")
    output: dict[str, list[np.ndarray]] = {}
    for raw_name, raw_batch in value.items():
        name = _validate_covariate_name(raw_name)
        if not isinstance(raw_batch, list) or len(raw_batch) != len(context_lengths):
            raise ValueError("DYNAMIC_COVARIATE_BATCH_MISMATCH")
        batch: list[np.ndarray] = []
        for raw_series, context_length in zip(
            raw_batch,
            context_lengths,
            strict=True,
        ):
            series = np.asarray(raw_series, dtype=np.float64)
            if (
                series.ndim != 1
                or len(series) != context_length + prediction_length
                or not np.isfinite(series).all()
            ):
                raise ValueError(
                    "DYNAMIC_NUMERICAL_COVARIATE_MUST_SPAN_CONTEXT_AND_HORIZON"
                )
            batch.append(series)
        output[name] = batch
    return output or None


def _prepare_dynamic_categorical_covariates(
    value: Any,
    *,
    context_lengths: list[int],
    prediction_length: int,
) -> dict[str, list[list[int | str]]] | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("DYNAMIC_CATEGORICAL_COVARIATES_MUST_BE_AN_OBJECT")
    output: dict[str, list[list[int | str]]] = {}
    for raw_name, raw_batch in value.items():
        name = _validate_covariate_name(raw_name)
        if not isinstance(raw_batch, list) or len(raw_batch) != len(context_lengths):
            raise ValueError("DYNAMIC_COVARIATE_BATCH_MISMATCH")
        batch: list[list[int | str]] = []
        for raw_series, context_length in zip(
            raw_batch,
            context_lengths,
            strict=True,
        ):
            if not isinstance(raw_series, list) or len(raw_series) != (
                context_length + prediction_length
            ):
                raise ValueError(
                    "DYNAMIC_CATEGORICAL_COVARIATE_MUST_SPAN_CONTEXT_AND_HORIZON"
                )
            if any(
                isinstance(item, bool) or not isinstance(item, (int, str))
                for item in raw_series
            ):
                raise ValueError("CATEGORICAL_COVARIATE_VALUES_MUST_BE_INT_OR_STRING")
            batch.append(raw_series)
        output[name] = batch
    return output or None


def _prepare_static_numerical_covariates(
    value: Any,
    *,
    batch_size: int,
) -> dict[str, list[float]] | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("STATIC_NUMERICAL_COVARIATES_MUST_BE_AN_OBJECT")
    output: dict[str, list[float]] = {}
    for raw_name, raw_values in value.items():
        name = _validate_covariate_name(raw_name)
        values = np.asarray(raw_values, dtype=np.float64)
        if (
            values.ndim != 1
            or len(values) != batch_size
            or not np.isfinite(values).all()
        ):
            raise ValueError("STATIC_NUMERICAL_COVARIATE_BATCH_MISMATCH")
        output[name] = values.tolist()
    return output or None


def _prepare_static_categorical_covariates(
    value: Any,
    *,
    batch_size: int,
) -> dict[str, list[int | str]] | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("STATIC_CATEGORICAL_COVARIATES_MUST_BE_AN_OBJECT")
    output: dict[str, list[int | str]] = {}
    for raw_name, raw_values in value.items():
        name = _validate_covariate_name(raw_name)
        if not isinstance(raw_values, list) or len(raw_values) != batch_size:
            raise ValueError("STATIC_CATEGORICAL_COVARIATE_BATCH_MISMATCH")
        if any(
            isinstance(item, bool) or not isinstance(item, (int, str))
            for item in raw_values
        ):
            raise ValueError("CATEGORICAL_COVARIATE_VALUES_MUST_BE_INT_OR_STRING")
        output[name] = raw_values
    return output or None


def _prepare_timesfm_covariates(
    payload: dict[str, Any],
    *,
    context_lengths: list[int],
    prediction_length: int,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    requested = "covariates" in payload or "multivariate" in payload
    contract_verified = _causal_covariate_contract_verified(payload)
    status: dict[str, Any] = {
        "requested": requested,
        "used": False,
        "mode": "univariate",
        "jointMultivariateRequested": "multivariate" in payload,
        "jointMultivariateUsed": False,
        "contractVersion": (
            TIMESFM_CAUSAL_CONTRACT_VERSION if contract_verified else None
        ),
        "contractVerified": contract_verified,
        "contractValidationScope": "caller_attestation_and_shape_only",
        "fallbackReason": None,
    }
    if not requested:
        status["fallbackReason"] = "not_requested"
        return None, status
    if not contract_verified:
        status["fallbackReason"] = "causal_contract_not_verified"
        return None, status

    covariates = payload.get("covariates")
    if not isinstance(covariates, dict):
        status["fallbackReason"] = "joint_multivariate_target_not_supported"
        return None, status

    context_count = len(context_lengths)
    prepared = {
        "dynamic_numerical_covariates": (
            _prepare_dynamic_numerical_covariates(
                covariates.get("dynamicNumerical"),
                context_lengths=context_lengths,
                prediction_length=prediction_length,
            )
        ),
        "dynamic_categorical_covariates": (
            _prepare_dynamic_categorical_covariates(
                covariates.get("dynamicCategorical"),
                context_lengths=context_lengths,
                prediction_length=prediction_length,
            )
        ),
        "static_numerical_covariates": _prepare_static_numerical_covariates(
            covariates.get("staticNumerical"),
            batch_size=context_count,
        ),
        "static_categorical_covariates": _prepare_static_categorical_covariates(
            covariates.get("staticCategorical"),
            batch_size=context_count,
        ),
    }
    if not any(value is not None for value in prepared.values()):
        raise ValueError("AT_LEAST_ONE_CAUSAL_COVARIATE_IS_REQUIRED")

    xreg_mode = covariates.get("xregMode", "xreg + timesfm")
    if xreg_mode not in {"xreg + timesfm", "timesfm + xreg"}:
        raise ValueError("UNSUPPORTED_TIMESFM_XREG_MODE")
    prepared["xreg_mode"] = xreg_mode
    status.update(
        {
            "used": True,
            "mode": "timesfm_xreg",
            "fallbackReason": None,
        }
    )
    return prepared, status


def forecast_batch(payload: dict[str, Any]) -> dict[str, Any]:
    config = ForecastConfig.from_environment()
    series = payload.get("series")
    if not isinstance(series, list) or not 1 <= len(series) <= 20:
        raise ValueError("SERIES_MUST_CONTAIN_BETWEEN_1_AND_20_ITEMS")
    prediction_length = int(payload.get("predictionLength", 4))
    if not 1 <= prediction_length <= 32:
        raise ValueError("PREDICTION_LENGTH_MUST_BE_BETWEEN_1_AND_32")

    family = _provider_family(config.model_id, config.provider)
    if family == "kronos_financial_kline":
        return forecast_kronos_batch(
            payload,
            config,
            series,
            prediction_length,
        )

    prepared: list[tuple[dict[str, Any], np.ndarray]] = []
    for item in series:
        if not isinstance(item, dict):
            raise ValueError("SERIES_ITEM_MUST_BE_AN_OBJECT")
        prepared.append((item, _validate_closes(item.get("closes", []))))

    if family == "timesfm_2_5":
        timesfm_covariates, covariate_status = _prepare_timesfm_covariates(
            payload,
            context_lengths=[len(closes) for _, closes in prepared],
            prediction_length=prediction_length,
        )
        pipeline = _load_timesfm_pipeline(
            config,
            enable_covariates=timesfm_covariates is not None,
            batch_size=len(prepared),
        )
        contexts = [
            np.asarray(np.log(closes), dtype=np.float32)
            for _, closes in prepared
        ]
        try:
            if timesfm_covariates is None:
                point_forecast, quantile_forecast = pipeline.forecast(
                    horizon=prediction_length,
                    inputs=contexts,
                )
            else:
                point_forecast, quantile_forecast = (
                    pipeline.forecast_with_covariates(
                        inputs=contexts,
                        **timesfm_covariates,
                    )
                )
        except (ImportError, ModuleNotFoundError) as error:
            if timesfm_covariates is None:
                raise
            raise RuntimeError(
                "TIMESFM_XREG_OPTIONAL_DEPENDENCY_MISSING_INSTALL_"
                "services/foundation-model/requirements-timesfm-xreg.txt"
            ) from error
        quantile_array, mean_array = _normalize_timesfm_outputs(
            point_forecast,
            quantile_forecast,
            expected_batch=len(prepared),
            prediction_length=prediction_length,
        )
        timesfm_package_version = _package_version("timesfm")
        timesfm_model_version = (
            f"{config.model_id}@{config.revision}+timesfm-{timesfm_package_version}"
            if config.revision is not None
            else f"{config.model_id}@timesfm-{timesfm_package_version}"
        )
        provider_metadata: dict[str, Any] = {
            "modelVersion": timesfm_model_version,
            "modelProvider": "google_research",
            "modelFamily": "timesfm_2_5",
            "checkpointFamily": "timesfm_2_5_200m_pytorch",
            "checkpointId": config.model_id,
            "checkpointRevision": config.revision,
            "checkpointLoadPolicy": {
                "localFilesOnly": config.local_files_only,
                "forceDownload": False,
                "revision": config.revision,
            },
            "pipelineClass": pipeline.__class__.__name__,
            "package": {
                "name": "timesfm",
                "version": timesfm_package_version,
            },
            "runtime": _timesfm_runtime_metadata(pipeline, config),
            "architectureMetadata": {
                "parameterCountLabel": "200M",
                "parameterCountApproximate": True,
                "checkpointContextLimit": 16384,
                "continuousQuantileHeadHorizonLimit": 1024,
                "adapterContextLimit": TIMESFM_ADAPTER_MAX_CONTEXT,
                "adapterHorizonLimit": TIMESFM_ADAPTER_MAX_HORIZON,
            },
            "quantileMetadata": {
                "available": True,
                "source": "continuous_quantile_head",
                "outputChannels": 10,
                "meanIndex": 0,
                "levels": DEFAULT_QUANTILES,
                "levelIndices": {
                    f"q{int(level * 100)}": index + 1
                    for index, level in enumerate(DEFAULT_QUANTILES)
                },
                "fixQuantileCrossing": True,
            },
        }
    else:
        import torch

        family, pipeline = _load_pipeline(config)
        contexts = [
            torch.tensor(np.log(closes), dtype=torch.float32)
            for _, closes in prepared
        ]
        quantiles, mean = pipeline.predict_quantiles(
            contexts,
            prediction_length=prediction_length,
            quantile_levels=DEFAULT_QUANTILES,
        )
        quantile_array, mean_array = _normalize_quantile_outputs(
            quantiles,
            mean,
            family=family,
            expected_batch=len(prepared),
        )
        covariates_requested = "covariates" in payload or "multivariate" in payload
        contract_verified = _causal_covariate_contract_verified(payload)
        covariate_status = {
            "requested": covariates_requested,
            "used": False,
            "mode": "univariate",
            "jointMultivariateRequested": "multivariate" in payload,
            "jointMultivariateUsed": False,
            "contractVersion": (
                TIMESFM_CAUSAL_CONTRACT_VERSION if contract_verified else None
            ),
            "contractVerified": contract_verified,
            "contractValidationScope": "caller_attestation_and_shape_only",
            "fallbackReason": (
                "provider_has_no_causal_covariate_adapter"
                if covariates_requested and contract_verified
                else (
                    "causal_contract_not_verified"
                    if covariates_requested
                    else "not_requested"
                )
            ),
        }
        chronos_package_version = _chronos_package_version()
        chronos_model_version = (
            f"{config.model_id}@{config.revision}"
            f"+chronos-forecasting-{chronos_package_version}"
            if config.revision is not None
            else (
                f"{config.model_id}@chronos-forecasting-"
                f"{chronos_package_version}"
            )
        )
        provider_metadata = {
            "modelVersion": chronos_model_version,
            "modelProvider": "amazon",
            "modelFamily": family,
            "checkpointFamily": (
                "amazon_chronos_2"
                if family == "chronos_2"
                else "amazon_chronos_bolt"
            ),
            "checkpointId": config.model_id,
            "checkpointRevision": config.revision,
            "checkpointLoadPolicy": {
                "localFilesOnly": config.local_files_only,
                "forceDownload": False,
                "revision": config.revision,
            },
            "pipelineClass": pipeline.__class__.__name__,
            "package": {
                "name": "chronos-forecasting",
                "version": chronos_package_version,
            },
            "runtime": {
                "framework": "pytorch",
                "device": "cpu",
                "dtype": "float32",
                "torchThreads": config.torch_threads,
            },
            "quantileMetadata": {
                "available": True,
                "source": "predict_quantiles",
                "outputChannels": 9,
                "meanOutputSeparate": True,
                "levels": DEFAULT_QUANTILES,
            },
        }

    results: list[dict[str, Any]] = []
    for index, (item, closes) in enumerate(prepared):
        final_log_quantiles = np.asarray(
            quantile_array[index, -1, :],
            dtype=np.float64,
        )
        last_log_price = float(np.log(closes[-1]))
        quantile_returns = np.exp(final_log_quantiles - last_log_price) - 1.0
        supplied_cost = max(
            0.0,
            float(item.get("transactionCostReturn", 0.0)),
        )
        edge_return = max(config.minimum_edge_return, supplied_cost)
        probabilities = _category_probabilities(
            quantile_returns,
            DEFAULT_QUANTILES,
            edge_return,
        )
        best_label = max(probabilities, key=probabilities.get)
        confidence = probabilities[best_label]
        prediction = (
            int(best_label)
            if best_label != "0"
            and confidence >= config.min_direction_probability
            else 0
        )
        results.append(
            {
                "symbol": str(item.get("symbol", "")).upper(),
                "timeframe": str(item.get("timeframe", "M15")).upper(),
                "timestamp": item.get("timestamp"),
                "prediction": prediction,
                "confidence": float(
                    probabilities[str(prediction)]
                    if str(prediction) in probabilities
                    else probabilities["0"]
                ),
                "probabilities": probabilities,
                "expectedReturn": float(
                    math.exp(float(mean_array[index, -1]) - last_log_price) - 1.0
                ),
                "medianReturn": float(quantile_returns[4]),
                "lowerReturn": float(quantile_returns[0]),
                "upperReturn": float(quantile_returns[-1]),
                "edgeReturn": float(edge_return),
                "predictionLength": prediction_length,
                "contextLength": int(len(closes)),
            }
        )
    return {
        **provider_metadata,
        "modelType": "pretrained_foundation_forecast",
        "researchOnly": True,
        "executionAllowed": False,
        "shadowOnly": True,
        "signalScope": "shadow_forecast_only",
        "license": "Apache-2.0",
        "covariatesUsed": bool(covariate_status["used"]),
        "covariateStatus": covariate_status,
        "checkpointEvidencePolicy": (
            "forward_after_checkpoint_release_or_verified_training_corpus_non_overlap"
        ),
        "results": results,
    }
