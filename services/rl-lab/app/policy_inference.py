from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from pymongo import MongoClient

from .config import Settings
from .resource_control import configure_torch_runtime
from .temporal_split import TEMPORAL_SPLIT_CONTRACT_VERSION
from .training_schemas import RlPredictRequest, RlPredictResult


ACTION_NAMES = ("hold", "target_long", "target_short", "target_flat", "reduce_half")


@dataclass(frozen=True)
class LoadedPolicy:
    version: str
    algorithm: str
    status: str
    feature_count: int
    model: Any


_CACHE: dict[str, LoadedPolicy] = {}


def _policy_has_current_locked_evidence(record: dict[str, Any]) -> bool:
    training_config = record.get("trainingConfig")
    quality_gate = record.get("qualityGate")
    if not isinstance(training_config, dict) or not isinstance(quality_gate, dict):
        return False
    evaluation = training_config.get("evaluationContract")
    return bool(
        training_config.get("temporalSplitContractVersion")
        == TEMPORAL_SPLIT_CONTRACT_VERSION
        and isinstance(evaluation, dict)
        and evaluation.get("contractVersion")
        == TEMPORAL_SPLIT_CONTRACT_VERSION
        and evaluation.get("sourceWindowDisjoint") is True
        and evaluation.get("selectionPolicy")
        == "train-and-selection-validation-only"
        and evaluation.get("finalEvaluationPolicy")
        == "frozen-policy-on-locked-holdout-once"
        and evaluation.get("stressPolicy")
        == "locked-holdout-with-multiplied-friction-only"
        and (
            record.get("status") == "rejected"
            or quality_gate.get("passed") is True
        )
    )


def compose_observation(request: RlPredictRequest) -> np.ndarray:
    portfolio = [
        request.position,
        request.unrealized_return,
        request.equity_return,
        request.drawdown,
        request.episode_progress,
        request.friction,
        request.position_size,
    ]
    return np.asarray([*request.features, *portfolio], dtype=np.float32)


def _eligible_policy_statuses(exploration: bool, settings: Settings) -> list[str]:
    statuses = ["evaluated", "approved_for_research"]
    shadow_rejected = bool(
        getattr(settings, "rl_shadow_allow_rejected_inference", False)
    )
    broker_demo_rejected = bool(
        getattr(settings, "rl_demo_allow_rejected_exploration", False)
    )
    if exploration and (shadow_rejected or broker_demo_rejected):
        statuses.append("rejected")
    return statuses


def _policy_record(version: str | None, exploration: bool, settings: Settings) -> dict[str, Any]:
    client = MongoClient(
        settings.mongo_uri,
        serverSelectionTimeoutMS=settings.mongo_server_selection_timeout_ms,
    )
    try:
        statuses = _eligible_policy_statuses(exploration, settings)
        query: dict[str, Any] = {
            "status": {"$in": statuses},
            "trainingConfig.temporalSplitContractVersion": (
                TEMPORAL_SPLIT_CONTRACT_VERSION
            ),
        }
        if version:
            query["policyVersion"] = version
        record = client[settings.mongo_db_name]["rlpolicies"].find_one(
            query,
            sort=[("createdAt", -1)],
        )
    finally:
        client.close()
    if not record:
        raise ValueError("ELIGIBLE_RL_POLICY_NOT_FOUND")
    if not _policy_has_current_locked_evidence(record):
        raise ValueError("RL_POLICY_LOCKED_HOLDOUT_CONTRACT_NOT_PROVEN")
    return record


def _load_policy(version: str | None, exploration: bool, settings: Settings) -> LoadedPolicy:
    record = _policy_record(version, exploration, settings)
    policy_version = str(record.get("policyVersion", ""))
    if policy_version in _CACHE:
        return _CACHE[policy_version]
    algorithm = str(record.get("algorithm", "")).lower()
    if algorithm not in {"ppo", "dqn"}:
        raise ValueError("RL_POLICY_ALGORITHM_UNSUPPORTED")
    artifact = Path(str(record.get("artifactPath", ""))).resolve()
    if not artifact.is_file():
        raise ValueError("RL_POLICY_ARTIFACT_NOT_FOUND")
    training_config = record.get("trainingConfig") or {}
    feature_count = int(training_config.get("featureCount") or 0)
    if feature_count < 1:
        feature_names = training_config.get("featureNames") or []
        feature_count = len(feature_names)
    if feature_count < 1:
        raise ValueError("RL_POLICY_FEATURE_METADATA_MISSING")
    if algorithm == "ppo":
        from stable_baselines3 import PPO

        model = PPO.load(str(artifact))
    else:
        from stable_baselines3 import DQN

        model = DQN.load(str(artifact))
    loaded = LoadedPolicy(
        version=policy_version,
        algorithm=algorithm,
        status=str(record.get("status")),
        feature_count=feature_count,
        model=model,
    )
    _CACHE[policy_version] = loaded
    return loaded


def _action_probabilities(policy: LoadedPolicy, observation: np.ndarray) -> np.ndarray:
    import torch

    configure_torch_runtime(torch)

    tensor, _ = policy.model.policy.obs_to_tensor(observation)
    with torch.no_grad():
        if policy.algorithm == "ppo":
            distribution = policy.model.policy.get_distribution(tensor)
            values = distribution.distribution.probs
        else:
            values = torch.softmax(policy.model.q_net(tensor), dim=1)
    probabilities = np.asarray(values.detach().cpu().numpy()[0], dtype=np.float64)
    if probabilities.shape != (len(ACTION_NAMES),) or not np.all(np.isfinite(probabilities)):
        raise ValueError("RL_POLICY_PROBABILITIES_INVALID")
    total = float(np.sum(probabilities))
    if total <= 0:
        raise ValueError("RL_POLICY_PROBABILITIES_INVALID")
    return probabilities / total


def predict_policy(request: RlPredictRequest, settings: Settings) -> RlPredictResult:
    policy = _load_policy(request.policy_version, request.exploration, settings)
    if policy.status == "rejected" and not request.exploration:
        raise ValueError("REJECTED_RL_POLICY_REQUIRES_EXPLORATION_MODE")
    if len(request.features) != policy.feature_count:
        raise ValueError("RL_POLICY_FEATURE_COUNT_MISMATCH")
    observation = compose_observation(request)
    expected_shape = tuple(policy.model.observation_space.shape or ())
    if expected_shape != observation.shape:
        raise ValueError("RL_POLICY_OBSERVATION_SHAPE_MISMATCH")
    # A rejected policy may sample its learned distribution only when the
    # caller explicitly requests demo exploration and the service setting
    # permits it. Evaluated policies remain deterministic.
    action_value, _ = policy.model.predict(
        observation,
        deterministic=not request.exploration,
    )
    action = int(np.asarray(action_value).reshape(-1)[0])
    if not 0 <= action < len(ACTION_NAMES):
        raise ValueError("RL_POLICY_ACTION_INVALID")
    probabilities = _action_probabilities(policy, observation)
    return RlPredictResult(
        policy_version=policy.version,
        algorithm=policy.algorithm,
        action=action,
        action_name=ACTION_NAMES[action],
        confidence=float(probabilities[action]),
        probabilities={
            ACTION_NAMES[index]: float(value)
            for index, value in enumerate(probabilities)
        },
        status=policy.status,
    )
