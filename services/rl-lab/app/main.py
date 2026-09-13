import gc
from threading import Lock

from fastapi import FastAPI, HTTPException

from .config import PROJECT_ROOT, settings
from .resource_control import (
    HeavyTrainingBusy,
    HeavyTrainingLease,
    configure_process_threads,
)

# Apply native thread limits before training.py imports NumPy or an agent
# imports Stable-Baselines/PyTorch.
configure_process_threads(
    settings.scientific_cpu_threads,
    settings.torch_num_interop_threads,
)

from .training import train_research_policy
from .training_schemas import RlPredictRequest, RlPredictResult, RlTrainRequest, RlTrainResult
from .policy_inference import predict_policy
from .offline_rl import predict_offline_cql, train_offline_cql
from .offline_schemas import (
    OfflinePredictRequest,
    OfflinePredictResult,
    OfflineTrainRequest,
    OfflineTrainResult,
)
app = FastAPI(title="RL Lab", version="0.1.0", description="Historical research only. No broker integration exists.")
training_lock = Lock()
@app.get("/health")
def health() -> dict[str, object]: return {"status": "ok", "researchOnly": True, "executionAllowed": settings.execution_allowed(), "mt5Integration": False, "autoDeploy": settings.rl_policy_auto_deploy, "rejectedPolicyShadowInference": settings.rl_shadow_allow_rejected_inference, "offlineRl": {"algorithm": "discrete-cql-terminal-v1", "shadowOnly": True, "executionAllowed": False, "grpoAuthorityWeight": 0.0}, "trainingBusy": training_lock.locked(), "cpuThreadBudget": {"scientific": settings.scientific_cpu_threads, "torchInterop": settings.torch_num_interop_threads, "hostLease": "storage/runtime/heavy-training.lock"}}
@app.post("/execute")
def execute() -> None:
    raise HTTPException(status_code=403, detail="RL_RESEARCH_ONLY_NO_EXECUTION_ENDPOINT")

@app.post("/predict", response_model=RlPredictResult)
def predict(request: RlPredictRequest) -> RlPredictResult:
    try:
        return predict_policy(request, settings)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/offline/predict", response_model=OfflinePredictResult)
def offline_predict(request: OfflinePredictRequest) -> OfflinePredictResult:
    try:
        return predict_offline_cql(request, settings)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

@app.post('/train', response_model=RlTrainResult)
def train(request: RlTrainRequest) -> RlTrainResult:
    if not settings.rl_enabled:
        return RlTrainResult(run_id=request.run_id, policy_version='', status='rejected', metrics={'reason_disabled': 1.0})
    if not training_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="TRAINING_ALREADY_RUNNING")
    lease = HeavyTrainingLease(
        PROJECT_ROOT,
        f"rl-lab:{request.algorithm}:{request.symbol}:{request.timeframe}",
    )
    try:
        try:
            lease.acquire()
        except HeavyTrainingBusy as error:
            raise HTTPException(status_code=409, detail=str(error)) from None
        try:
            return train_research_policy(request, settings)
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
    finally:
        try:
            if lease.acquired:
                gc.collect()
        finally:
            try:
                lease.release()
            finally:
                training_lock.release()


@app.post("/offline/train", response_model=OfflineTrainResult)
def offline_train(request: OfflineTrainRequest) -> OfflineTrainResult:
    if not settings.rl_enabled:
        return OfflineTrainResult(
            run_id=request.run_id,
            status="blocked",
            detail="RL_TRAINING_DISABLED",
            metrics={},
            readiness={"ready": False, "reasons": ["RL_TRAINING_DISABLED"]},
            grpo_readiness={
                "ready": False,
                "authorityWeight": 0.0,
                "reason": "GRPO_REAL_GROUPED_COUNTERFACTUAL_ACTION_OUTCOMES_MISSING",
            },
        )
    if not training_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="TRAINING_ALREADY_RUNNING")
    lease = HeavyTrainingLease(
        PROJECT_ROOT,
        f"rl-lab:offline-cql:{request.symbol}:{request.timeframe}",
    )
    try:
        try:
            lease.acquire()
        except HeavyTrainingBusy as error:
            raise HTTPException(status_code=409, detail=str(error)) from None
        try:
            return train_offline_cql(request, settings)
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
    finally:
        try:
            if lease.acquired:
                gc.collect()
        finally:
            try:
                lease.release()
            finally:
                training_lock.release()
