import gc
import logging
import re
import sys
from datetime import datetime, timezone
from threading import Lock

from fastapi import FastAPI, HTTPException

from .config import PROJECT_ROOT, settings
from .resource_control import (
    HeavyTrainingBusy,
    HeavyTrainingLease,
    configure_process_threads,
)
from .training_progress import (
    begin_training_progress,
    checkpoint_training_progress,
    current_training_progress,
    finish_training_progress,
)

# This must run before train.py (NumPy/scikit/PyTorch) is imported.
configure_process_threads(
    settings.scientific_cpu_threads,
    settings.torch_num_interop_threads,
)

from .mongo_logger import MongoRunLogger
from .schemas import (
    NewsLanguagePrediction,
    NewsLanguagePredictRequest,
    NewsLanguageTrainRequest,
    NewsLanguageTrainResult,
    TrainRequest,
    TrainResult,
)

app = FastAPI(title="Model Training", version="0.3.0")
training_lock = Lock()
logger = logging.getLogger(__name__)
_completed_results: dict[str, TrainResult] = {}
_completed_results_limit = 128


def _available_memory_mb() -> int | None:
    """Return host-available RAM + page-file headroom when psutil exists.

    The service is also shipped in minimal containers where psutil may not be
    installed.  In that case the guard is observationally disabled rather than
    making training unavailable.
    """

    try:
        import psutil

        return max(0, int(psutil.virtual_memory().available / (1024 * 1024)))
    except Exception:
        return None


def _assert_training_memory_budget(algorithm: str | None = None) -> None:
    """Reject only fits whose own resource class lacks safe headroom.

    LightGBM is the bounded primary tabular learner.  Neural challengers can
    import PyTorch and therefore retain the stricter global headroom floor.
    Keeping this distinction here prevents a large, already-finished API
    dataset response from starving safe tabular research while still failing
    closed before a neural import can exhaust the host.
    """

    normalized_algorithm = str(algorithm or "").strip().lower()
    minimum = int(
        settings.model_lightgbm_min_available_memory_mb
        if normalized_algorithm in {"lightgbm", "lightgbm_hurdle"}
        else settings.model_min_available_memory_mb
    )
    if minimum <= 0:
        return
    available = _available_memory_mb()
    if available is not None and available < minimum:
        raise HTTPException(
            status_code=503,
            detail=(
                "TRAINING_RESOURCE_GUARD:"
                f"AVAILABLE_MEMORY_{available}MB_BELOW_{minimum}MB"
            ),
        )


def _remember_completed_result(result: TrainResult) -> None:
    """Keep a small in-process idempotency cache for interrupted callers."""

    _completed_results[result.run_id] = result
    while len(_completed_results) > _completed_results_limit:
        oldest_run_id = next(iter(_completed_results))
        _completed_results.pop(oldest_run_id, None)


def _load_completed_result(run_id: str) -> TrainResult | None:
    cached = _completed_results.get(run_id)
    if cached is not None:
        return cached
    # A process restart should still be able to recover a result that was
    # persisted before the caller lost its socket.  This lookup is
    # intentionally best-effort and never changes the normal training path.
    try:
        result = MongoRunLogger(settings).load_completed_result(run_id)
    except Exception:
        return None
    if result is not None:
        _remember_completed_result(result)
    return result


def _internal_error_detail(error: Exception) -> str:
    """Return a stable error code without exposing exception messages."""

    exception_name = type(error).__name__
    snake_case_name = re.sub(
        r"(?<=[a-z0-9])(?=[A-Z])",
        "_",
        exception_name,
    )
    safe_name = re.sub(r"[^A-Z0-9_]", "_", snake_case_name.upper())
    safe_name = safe_name.strip("_")[:80] or "EXCEPTION"
    return f"TRAINING_INTERNAL_ERROR:{safe_name}"


def _cleanup_training_resources() -> None:
    """Best-effort cleanup after a fit while the training lock is still held.

    Neural estimators and early validation failures can leave cyclic Python
    references alive until a later collection.  PyTorch also keeps released
    CUDA blocks in its process-local allocator.  Do not import torch solely
    for cleanup: importing it under memory pressure would defeat the resource
    guard, so only clear its cache when the trainer already loaded it.
    """

    try:
        gc.collect()
    except Exception as error:
        logger.warning(
            "Training cleanup failed stage=gc exception_type=%s",
            type(error).__name__,
        )

    torch_module = sys.modules.get("torch")
    if torch_module is None:
        return
    try:
        cuda = getattr(torch_module, "cuda", None)
        empty_cache = getattr(cuda, "empty_cache", None)
        if callable(empty_cache):
            empty_cache()
    except Exception as error:
        # Cleanup must never replace a valid training result or mask the
        # original validation/training exception.
        logger.warning(
            "Training cleanup failed stage=torch_cuda_cache "
            "exception_type=%s",
            type(error).__name__,
        )


@app.get("/health")
def health() -> dict[str, object]:
    return {
        "status": "ok",
        "autoDeploy": False,
        "minimumSamples": settings.model_min_training_samples,
        "memoryGuardMb": {
            "lightgbm": settings.model_lightgbm_min_available_memory_mb,
            "neural_and_other": settings.model_min_available_memory_mb,
        },
        "cpuThreadBudget": {
            "scientific": settings.scientific_cpu_threads,
            "torchInterop": settings.torch_num_interop_threads,
            "hostLease": "storage/runtime/heavy-training.lock",
        },
        "algorithms": [
            "logistic_regression",
            "random_forest",
            "xgboost",
            "lightgbm",
            "lightgbm_hurdle",
            "ensemble",
            "tabm",
            "temporal_cnn",
            "patchtst",
            "causal_ssm",
        ],
        "researchOnlyAlgorithms": [
            "tabm",
            "temporal_cnn",
            "patchtst",
            "causal_ssm",
        ],
        "researchOnlyModelTypes": [
            "unified_impulse_5m",
            "unified_opportunity_5m",
        ],
        "neuralChallengers": [
            {
                "architecture": "TabM",
                "inputKind": "flat_numeric_state",
                "deploymentStage": "challenger_shadow",
                "finalTradeDecision": False,
            },
            {
                "architecture": "CausalTCN",
                "inputKind": "causal_sequence",
                "inputContractVersion": "causal-sequence-v1",
                "deploymentStage": "challenger_shadow",
                "finalTradeDecision": False,
            },
            {
                "architecture": "patchtst_lite_v1",
                "inputKind": "causal_sequence",
                "inputContractVersion": "causal-sequence-v1",
                "channelIndependent": True,
                "deploymentStage": "challenger_shadow",
                "finalTradeDecision": False,
            },
            {
                "architecture": "causal_ssm_v1",
                "implementation": "stable_diagonal_causal_scan_v1",
                "officialMamba": False,
                "inputKind": "causal_sequence",
                "inputContractVersion": "causal-sequence-v1",
                "deploymentStage": "challenger_shadow",
                "finalTradeDecision": False,
            },
        ],
        "labelClasses": [-1, 0, 1],
        "split": "purged_walk_forward_with_calibration_and_locked_holdout",
        "validationModeDefault": "auto_walk_forward_when_timestamps_are_available",
        "walkForward": {
            "defaultFolds": settings.model_walk_forward_folds,
            "minimumSeeds": settings.model_walk_forward_min_seeds,
            "holdoutUsedForSelection": False,
            "autoDeploy": False,
        },
        "unifiedPerSymbolTraining": {
            "contractVersion": "unified-per-symbol-estimator-v1",
            "artifactSchemaVersion": 5,
            "trainingSymbolRequired": True,
            "pooledEstimatorPromotionAllowed": False,
            "promotionUnit": "one_symbol_one_horizon_one_estimator",
        },
        "trainingBusy": training_lock.locked(),
        "trainingProgress": current_training_progress(),
        "newsLanguage": {
            "architecture": "hybrid_multilingual_minilm_char_word_v2",
            "inputKind": "raw_multilingual_text",
            "structuredOutput": "news-language-structured-v2",
            "multilingualEncoder": settings.news_language_embedding_model,
            "encoderFrozen": True,
            "independentTeacherEvaluation": True,
            "localSelfLabelsExcluded": True,
            "sourceMetadataUsedAsFeature": False,
            "researchOnly": True,
            "executionAllowed": False,
        },
    }


@app.get("/news-language/status")
def get_news_language_status() -> dict[str, object]:
    from .news_language import news_language_status

    return news_language_status(settings)


@app.post(
    "/news-language/train",
    response_model=NewsLanguageTrainResult,
)
def train_news_language(
    request: NewsLanguageTrainRequest,
) -> NewsLanguageTrainResult:
    if not training_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="TRAINING_ALREADY_RUNNING")
    lease = HeavyTrainingLease(PROJECT_ROOT, "model-training:news-language")
    try:
        try:
            lease.acquire()
        except HeavyTrainingBusy as error:
            raise HTTPException(status_code=409, detail=str(error)) from None
        try:
            from .news_language import train_news_language_model

            return train_news_language_model(request, settings)
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        except HTTPException:
            raise
        except Exception as error:
            logger.exception(
                "Unhandled news-language training failure exception_type=%s",
                type(error).__name__,
            )
            raise HTTPException(
                status_code=500,
                detail=_internal_error_detail(error),
            ) from error
    finally:
        try:
            if lease.acquired:
                _cleanup_training_resources()
        finally:
            try:
                lease.release()
            finally:
                training_lock.release()


@app.post(
    "/news-language/predict",
    response_model=NewsLanguagePrediction,
)
def predict_news_language(
    request: NewsLanguagePredictRequest,
) -> NewsLanguagePrediction:
    from .news_language import predict_news_language as predict

    try:
        return predict(request, settings)
    except ValueError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@app.post("/train", response_model=TrainResult)
def train_model(request: TrainRequest) -> TrainResult:
    previous_result = _load_completed_result(request.run_id)
    if previous_result is not None:
        return previous_result

    # Keep the always-on service lightweight. NumPy/SciPy/scikit-learn are
    # imported only for an explicit, resource-approved training request.
    _assert_training_memory_budget(request.algorithm)
    if not training_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="TRAINING_ALREADY_RUNNING")
    lease = HeavyTrainingLease(
        PROJECT_ROOT,
        f"model-training:{request.model_type}:{request.algorithm}",
    )
    try:
        lease.acquire()
    except HeavyTrainingBusy as error:
        training_lock.release()
        raise HTTPException(status_code=409, detail=str(error)) from None
    started_at = datetime.now(timezone.utc)
    begin_training_progress(
        run_id=request.run_id,
        algorithm=request.algorithm,
        model_type=request.model_type,
        training_symbol=request.training_symbol,
    )
    try:
        try:
            try:
                # Import only after both the service-local and host-wide
                # leases are held. A rejected concurrent request must not
                # initialize native scientific thread pools.
                from .train import train

                result = train(request, settings)
            except ValueError as error:
                # The original traceback can retain the large sequence
                # dataset frame through FastAPI's exception handling. Copy
                # the stable validation code, detach that traceback, and let
                # the finally cleanup reclaim it before the next head starts.
                detail = str(error)
                error.__traceback__ = None
                raise HTTPException(status_code=422, detail=detail) from None
            if result.status == "partial":
                # A fold/seed checkpoint is evaluation evidence only. It must
                # never enter Mongo/model registry or the completed-run cache
                # where a caller could mistake it for a usable artifact.
                checkpoint_training_progress()
                return result
            MongoRunLogger(settings).save(
                request=request,
                result=result,
                started_at=started_at,
                finished_at=datetime.now(timezone.utc),
            )
            _remember_completed_result(result)
            finish_training_progress("completed")
            return result
        except HTTPException as error:
            finish_training_progress("failed")
            # Preserve the HTTP contract without retaining an upstream
            # trainer traceback that may own large NumPy/PyTorch tensors.
            error.__traceback__ = None
            raise error from None
        except Exception as error:
            finish_training_progress("failed")
            # Keep the complete traceback in the service log for operators, but
            # expose only the exception class to callers. Exception messages can
            # contain dataset values, paths, credentials, or other sensitive
            # context and must not cross the HTTP boundary.
            logger.exception(
                "Unhandled model-training failure run_id=%s model_type=%s "
                "exception_type=%s",
                request.run_id,
                request.model_type,
                type(error).__name__,
            )
            detail = _internal_error_detail(error)
            error.__traceback__ = None
            raise HTTPException(
                status_code=500,
                detail=detail,
            ) from None
    finally:
        # Keep the lock held until cleanup completes so the next horizon
        # cannot enter while objects from this fit are still being reclaimed.
        try:
            _cleanup_training_resources()
        finally:
            try:
                lease.release()
            finally:
                training_lock.release()
