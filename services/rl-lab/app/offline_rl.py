from __future__ import annotations

from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import errno
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any

import numpy as np

from .config import Settings
from .offline_schemas import (
    GRPO_READINESS_CONTRACT,
    OFFLINE_ACTION_CONTRACT,
    OFFLINE_ALGORITHM,
    OFFLINE_TRANSITION_CONTRACT,
    OfflinePredictRequest,
    OfflinePredictResult,
    OfflineTrainRequest,
    OfflineTrainResult,
)
from .resource_control import configure_torch_runtime


ACTION_NAMES = ("hold", "target_long", "target_short")
ARTIFACT_CONTRACT = "offline-cql-shadow-artifact-v1"


def _utc(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _split_counts(total: int) -> tuple[int, int, int]:
    train = int(total * 0.60)
    validation = int(total * 0.20)
    locked = total - train - validation
    return train, validation, locked


def grpo_readiness() -> dict[str, object]:
    """GRPO needs real grouped outcomes for every candidate action.

    A closed directional trade supplies one factual action. Inferring the
    opposite direction's stop/target path from its terminal return would be a
    fabricated counterfactual, so GRPO remains explicitly unavailable.
    """
    return {
        "schemaVersion": GRPO_READINESS_CONTRACT,
        "ready": False,
        "groupedCounterfactualActionSets": 0,
        "requiredActionsPerGroup": 3,
        "authorityWeight": 0.0,
        "executionAllowed": False,
        "reason": "GRPO_REAL_GROUPED_COUNTERFACTUAL_ACTION_OUTCOMES_MISSING",
    }


def assess_readiness(request: OfflineTrainRequest) -> dict[str, object]:
    transitions = sorted(request.transitions, key=lambda item: _utc(item.state_timestamp))
    total = len(transitions)
    train_count, validation_count, locked_count = _split_counts(total)
    counts = Counter(item.action for item in transitions)
    locked = transitions[train_count + validation_count :]
    locked_counts = Counter(item.action for item in locked)
    independent_days = len({_utc(item.state_timestamp).date() for item in transitions})
    minimum_locked_action = max(2, request.minimum_action_samples // 5)
    reasons: list[str] = []
    if total < request.minimum_transitions:
        reasons.append("OFFLINE_RL_TRANSITIONS_BELOW_MINIMUM")
    if train_count < 30 or validation_count < 10 or locked_count < 10:
        reasons.append("OFFLINE_RL_CHRONOLOGICAL_SPLITS_TOO_SMALL")
    for action, label in ((1, "LONG"), (2, "SHORT")):
        if counts[action] < request.minimum_action_samples:
            reasons.append(f"OFFLINE_RL_{label}_SUPPORT_BELOW_MINIMUM")
        if locked_counts[action] < minimum_locked_action:
            reasons.append(f"OFFLINE_RL_LOCKED_{label}_SUPPORT_BELOW_MINIMUM")
    if independent_days < request.minimum_independent_days:
        reasons.append("OFFLINE_RL_INDEPENDENT_DAYS_BELOW_MINIMUM")
    if any(item.behavior_probability < 0.01 for item in transitions):
        reasons.append("OFFLINE_RL_LOGGED_PROPENSITY_BELOW_SAFE_MINIMUM")
    if any(not item.done for item in transitions):
        reasons.append("OFFLINE_RL_NON_TERMINAL_TRANSITION_UNSUPPORTED")
    return {
        "schemaVersion": "offline-cql-readiness-v1",
        "ready": len(reasons) == 0,
        "transitionContractVersion": OFFLINE_TRANSITION_CONTRACT,
        "actionContractVersion": OFFLINE_ACTION_CONTRACT,
        "algorithm": OFFLINE_ALGORITHM,
        "totalTransitions": total,
        "trainTransitions": train_count,
        "validationTransitions": validation_count,
        "lockedHoldoutTransitions": locked_count,
        "longTransitions": counts[1],
        "shortTransitions": counts[2],
        "lockedLongTransitions": locked_counts[1],
        "lockedShortTransitions": locked_counts[2],
        "independentDays": independent_days,
        "holdValueSource": "exact_flat_pre_entry_return_zero_not_synthetic_broker_action",
        "behaviorProbabilitySource": request.behavior_probability_source,
        "reasons": reasons,
        "executionAllowed": False,
    }


def _metrics_from_readiness(readiness: dict[str, object]) -> dict[str, float]:
    keys = (
        "totalTransitions",
        "trainTransitions",
        "validationTransitions",
        "lockedHoldoutTransitions",
        "longTransitions",
        "shortTransitions",
        "lockedLongTransitions",
        "lockedShortTransitions",
        "independentDays",
    )
    return {
        f"readiness_{key}": float(readiness.get(key, 0))
        for key in keys
    }


def _softmax(values: np.ndarray, temperature: float = 0.5) -> np.ndarray:
    logits = np.clip(values / max(temperature, 1e-6), -40.0, 40.0)
    logits -= np.max(logits, axis=1, keepdims=True)
    exponent = np.exp(logits)
    return exponent / np.sum(exponent, axis=1, keepdims=True)


def _wis(weights: np.ndarray, rewards: np.ndarray) -> float:
    denominator = float(np.sum(weights))
    if denominator <= np.finfo(np.float64).eps:
        return 0.0
    return float(np.sum(weights * rewards) / denominator)


def _bootstrap_lower_bound(
    rng: np.random.Generator,
    values: np.ndarray,
    weights: np.ndarray | None = None,
    draws: int = 300,
) -> float:
    if len(values) < 2:
        return float(values[0]) if len(values) else 0.0
    estimates: list[float] = []
    for _ in range(draws):
        indices = rng.integers(0, len(values), size=len(values))
        if weights is None:
            estimates.append(float(np.mean(values[indices])))
        else:
            estimates.append(_wis(weights[indices], values[indices]))
    return float(np.quantile(np.asarray(estimates, dtype=np.float64), 0.05))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _replace_with_retry(
    source: Path,
    target: Path,
    *,
    attempts: int = 6,
    initial_delay_seconds: float = 0.025,
) -> None:
    """Atomically publish an artifact despite transient Windows file locks.

    `os.replace` never removes the existing good target before a successful
    swap. If all attempts fail, only the unpublished temporary file is cleaned
    up and the previous artifact remains intact.
    """
    delay = initial_delay_seconds
    last_error: OSError | None = None
    for attempt in range(attempts):
        try:
            os.replace(source, target)
            return
        except OSError as error:
            last_error = error
            retryable = isinstance(error, PermissionError) or error.errno in {
                errno.EACCES,
                errno.EBUSY,
                errno.EPERM,
            } or getattr(error, "winerror", None) in {5, 32, 33}
            if not retryable:
                break
            if attempt + 1 < attempts:
                time.sleep(delay)
                delay = min(0.4, delay * 2)
    try:
        source.unlink(missing_ok=True)
    except OSError:
        pass
    assert last_error is not None
    raise last_error


def _atomic_json(path: Path, payload: dict[str, object]) -> None:
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
    )
    _replace_with_retry(temporary, path)


def _network(feature_count: int):
    import torch

    class ConservativeDirectionalQ(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            hidden = min(128, max(32, feature_count))
            self.directional = torch.nn.Sequential(
                torch.nn.Linear(feature_count, hidden),
                torch.nn.LayerNorm(hidden),
                torch.nn.SiLU(),
                torch.nn.Linear(hidden, hidden),
                torch.nn.SiLU(),
                torch.nn.Linear(hidden, 2),
            )

        def forward(self, state):
            directional = self.directional(state)
            # A flat pre-entry action has exactly zero trading return and no
            # execution cost. It is a domain identity, not a fabricated logged
            # broker action.
            hold = torch.zeros(
                (directional.shape[0], 1),
                dtype=directional.dtype,
                device=directional.device,
            )
            return torch.cat((hold, directional), dim=1)

    return ConservativeDirectionalQ()


def _q_numpy(model, states: np.ndarray) -> np.ndarray:
    import torch

    with torch.no_grad():
        tensor = torch.as_tensor(states, dtype=torch.float32)
        return np.asarray(model(tensor).cpu().numpy(), dtype=np.float64)


def train_offline_cql(
    request: OfflineTrainRequest,
    settings: Settings,
) -> OfflineTrainResult:
    readiness = assess_readiness(request)
    grpo = grpo_readiness()
    if not readiness["ready"]:
        return OfflineTrainResult(
            run_id=request.run_id,
            status="blocked",
            detail="OFFLINE_RL_TRANSITION_READINESS_BLOCKED",
            metrics=_metrics_from_readiness(readiness),
            readiness=readiness,
            grpo_readiness=grpo,
        )

    import torch
    import torch.nn.functional as functional

    configure_torch_runtime(
        torch,
        settings.scientific_cpu_threads,
        settings.torch_num_interop_threads,
    )
    torch.manual_seed(request.seed)
    np.random.seed(request.seed)
    random.seed(request.seed)

    transitions = sorted(request.transitions, key=lambda item: _utc(item.state_timestamp))
    states = np.asarray([item.state for item in transitions], dtype=np.float32)
    actions = np.asarray([item.action for item in transitions], dtype=np.int64)
    rewards = np.asarray([item.reward for item in transitions], dtype=np.float64)
    costs = np.asarray([item.actual_cost_return for item in transitions], dtype=np.float64)
    behavior = np.asarray(
        [item.behavior_probability for item in transitions], dtype=np.float64
    )
    train_count, validation_count, _ = _split_counts(len(transitions))
    validation_end = train_count + validation_count

    mean = np.mean(states[:train_count], axis=0, dtype=np.float64).astype(np.float32)
    standard = np.std(states[:train_count], axis=0, dtype=np.float64).astype(np.float32)
    standard = np.where(standard < 1e-6, 1.0, standard).astype(np.float32)
    normalized = ((states - mean) / standard).astype(np.float32)
    scaled_rewards = (rewards * request.reward_scale).astype(np.float32)

    model = _network(states.shape[1])
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=request.learning_rate, weight_decay=1e-4
    )
    generator = np.random.default_rng(request.seed)
    best_validation = math.inf
    best_state: dict[str, Any] | None = None
    stale_epochs = 0
    epochs_completed = 0
    batch_size = min(request.batch_size, train_count)
    for epoch in range(request.epochs):
        model.train()
        order = generator.permutation(train_count)
        for start in range(0, train_count, batch_size):
            indices = order[start : start + batch_size]
            batch_state = torch.as_tensor(normalized[indices], dtype=torch.float32)
            batch_action = torch.as_tensor(actions[indices], dtype=torch.long)
            batch_reward = torch.as_tensor(scaled_rewards[indices], dtype=torch.float32)
            q_values = model(batch_state)
            logged_q = q_values.gather(1, batch_action[:, None]).squeeze(1)
            bellman = functional.smooth_l1_loss(logged_q, batch_reward)
            conservative = (
                torch.logsumexp(q_values, dim=1) - logged_q
            ).mean()
            loss = bellman + (request.conservative_alpha * conservative)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        validation_slice = slice(train_count, validation_end)
        validation_q = _q_numpy(model, normalized[validation_slice])
        selected = validation_q[
            np.arange(validation_count), actions[validation_slice]
        ]
        validation_loss = float(
            np.mean(np.abs(selected - scaled_rewards[validation_slice]))
        )
        epochs_completed = epoch + 1
        if validation_loss < best_validation - 1e-6:
            best_validation = validation_loss
            best_state = deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= 20:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    locked_slice = slice(validation_end, len(transitions))
    locked_states = normalized[locked_slice]
    locked_actions = actions[locked_slice]
    locked_rewards = rewards[locked_slice]
    locked_costs = costs[locked_slice]
    locked_behavior = behavior[locked_slice]
    q_scaled = _q_numpy(model, locked_states)
    q_returns = q_scaled / request.reward_scale
    target_probabilities = _softmax(q_scaled)
    target_logged = target_probabilities[
        np.arange(len(locked_actions)), locked_actions
    ]
    importance = np.clip(target_logged / locked_behavior, 0.0, 20.0)
    direct = np.sum(target_probabilities * q_returns, axis=1)
    logged_q = q_returns[np.arange(len(locked_actions)), locked_actions]
    doubly_robust_samples = direct + (importance * (locked_rewards - logged_q))
    wis = _wis(importance, locked_rewards)
    doubly_robust = float(np.mean(doubly_robust_samples))
    effective_sample_size = float(
        np.sum(importance) ** 2
        / max(float(np.sum(np.square(importance))), np.finfo(np.float64).eps)
    )
    stress_rewards = locked_rewards - (0.5 * locked_costs)
    stress_dr_samples = direct + (importance * (stress_rewards - logged_q))
    stress_dr = float(np.mean(stress_dr_samples))
    bootstrap = np.random.default_rng(request.seed + 91_337)
    dr_lower = _bootstrap_lower_bound(bootstrap, doubly_robust_samples)
    stress_dr_lower = _bootstrap_lower_bound(bootstrap, stress_dr_samples)
    wis_lower = _bootstrap_lower_bound(
        bootstrap, locked_rewards, weights=importance
    )
    selected_actions = np.argmax(target_probabilities, axis=1)
    active_predictions = int(np.sum(selected_actions != 0))
    hold_fraction = float(np.mean(selected_actions == 0))

    gate_reasons: list[str] = []
    if effective_sample_size < 10:
        gate_reasons.append("OFFLINE_RL_OPE_EFFECTIVE_SAMPLE_SIZE_BELOW_MINIMUM")
    if active_predictions < 5:
        gate_reasons.append("OFFLINE_RL_LOCKED_ACTIVE_PREDICTIONS_BELOW_MINIMUM")
    if not dr_lower > 0:
        gate_reasons.append("OFFLINE_RL_DR_LOWER_BOUND_NOT_POSITIVE")
    if not stress_dr_lower > 0:
        gate_reasons.append("OFFLINE_RL_STRESS_DR_LOWER_BOUND_NOT_POSITIVE")
    status = "evaluated" if not gate_reasons else "rejected"
    now = datetime.now(timezone.utc)
    policy_version = (
        f"offline-cql-{request.symbol.upper()}-"
        f"{now.strftime('%Y%m%d%H%M%S%f')}"
    )
    metrics = {
        **_metrics_from_readiness(readiness),
        "epochs_completed": float(epochs_completed),
        "best_validation_absolute_td_error": float(best_validation),
        "locked_behavior_mean_reward": float(np.mean(locked_rewards)),
        "ope_wis_return": wis,
        "ope_wis_lower_95": wis_lower,
        "ope_doubly_robust_return": doubly_robust,
        "ope_doubly_robust_lower_95": dr_lower,
        "ope_stress_doubly_robust_return": stress_dr,
        "ope_stress_doubly_robust_lower_95": stress_dr_lower,
        "ope_effective_sample_size": effective_sample_size,
        "ope_max_importance_ratio": float(np.max(importance)),
        "locked_active_predictions": float(active_predictions),
        "locked_hold_fraction": hold_fraction,
        "quality_gate_passed": float(not gate_reasons),
        "quality_gate_rejection_count": float(len(gate_reasons)),
    }

    artifact_root = settings.artifacts_path / "offline-cql"
    artifact_root.mkdir(parents=True, exist_ok=True)
    artifact_path = artifact_root / f"{policy_version}.pt"
    temporary_artifact = artifact_path.with_suffix(
        f".pt.{os.getpid()}.tmp"
    )
    torch.save(
        {
            "artifactContract": ARTIFACT_CONTRACT,
            "policyVersion": policy_version,
            "algorithm": OFFLINE_ALGORITHM,
            "status": status,
            "featureCount": len(request.feature_names),
            "normalizationMean": torch.as_tensor(mean, dtype=torch.float32),
            "normalizationStd": torch.as_tensor(standard, dtype=torch.float32),
            "rewardScale": float(request.reward_scale),
            "stateDict": model.state_dict(),
        },
        temporary_artifact,
    )
    _replace_with_retry(temporary_artifact, artifact_path)
    artifact_sha256 = _sha256(artifact_path)
    metadata_path = artifact_root / f"{policy_version}.metadata.json"
    transition_fingerprint = hashlib.sha256(
        json.dumps(
            [item.transition_id for item in transitions],
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    metadata: dict[str, object] = {
        "artifactContract": ARTIFACT_CONTRACT,
        "policyVersion": policy_version,
        "algorithm": OFFLINE_ALGORITHM,
        "architecture": "terminal_contextual_cql_mlp_hold_zero_v1",
        "status": status,
        "createdAt": now.isoformat(),
        "artifactPath": str(artifact_path.resolve()),
        "artifactSha256": artifact_sha256,
        "researchOnly": True,
        "shadowOnly": True,
        "executionAllowed": False,
        "autoDeployAllowed": False,
        "authorityWeight": 0.0,
        "symbol": request.symbol.upper(),
        "timeframe": request.timeframe,
        "featureNames": request.feature_names,
        "featureCount": len(request.feature_names),
        "featureSetHash": request.feature_set_hash,
        "stateVersion": request.state_version,
        "datasetLineage": request.dataset_lineage,
        "transitionFingerprint": transition_fingerprint,
        "transitionContractVersion": request.transition_contract_version,
        "actionContractVersion": request.action_contract_version,
        "rewardContractVersion": request.reward_contract_version,
        "behaviorProbabilitySource": request.behavior_probability_source,
        "chronologicalSplit": {
            "train": train_count,
            "validation": validation_count,
            "lockedHoldout": len(transitions) - validation_end,
            "lockedHoldoutFirstTimestamp": transitions[
                validation_end
            ].state_timestamp,
        },
        "readiness": readiness,
        "grpoReadiness": grpo,
        "qualityGate": {"passed": not gate_reasons, "reasons": gate_reasons},
        "metrics": metrics,
    }
    _atomic_json(metadata_path, metadata)
    return OfflineTrainResult(
        run_id=request.run_id,
        policy_version=policy_version,
        status=status,
        detail=(
            "OFFLINE_CQL_LOCKED_OPE_EVALUATED"
            if status == "evaluated"
            else "OFFLINE_CQL_REJECTED_BY_LOCKED_OPE_GATE"
        ),
        metrics=metrics,
        readiness=readiness,
        grpo_readiness=grpo,
        artifact_path=str(artifact_path.resolve()),
    )


def _safe_artifact(
    policy_version: str, settings: Settings
) -> tuple[dict[str, Any], dict[str, Any], Any]:
    if not policy_version or any(
        character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-"
        for character in policy_version
    ):
        raise ValueError("OFFLINE_RL_POLICY_VERSION_INVALID")
    root = (settings.artifacts_path / "offline-cql").resolve()
    metadata_path = (root / f"{policy_version}.metadata.json").resolve()
    if not metadata_path.is_relative_to(root) or not metadata_path.is_file():
        raise ValueError("OFFLINE_RL_METADATA_NOT_FOUND")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if (
        metadata.get("artifactContract") != ARTIFACT_CONTRACT
        or metadata.get("algorithm") != OFFLINE_ALGORITHM
        or metadata.get("researchOnly") is not True
        or metadata.get("shadowOnly") is not True
        or metadata.get("executionAllowed") is not False
        or float(metadata.get("authorityWeight", 1.0)) != 0.0
    ):
        raise ValueError("OFFLINE_RL_METADATA_SAFETY_CONTRACT_INVALID")
    artifact_path = Path(str(metadata.get("artifactPath", ""))).resolve()
    if not artifact_path.is_relative_to(root) or not artifact_path.is_file():
        raise ValueError("OFFLINE_RL_ARTIFACT_PATH_INVALID")
    if _sha256(artifact_path) != metadata.get("artifactSha256"):
        raise ValueError("OFFLINE_RL_ARTIFACT_INTEGRITY_FAILED")
    import torch

    payload = torch.load(artifact_path, map_location="cpu", weights_only=True)
    feature_count = int(payload.get("featureCount", 0))
    if feature_count != int(metadata.get("featureCount", -1)):
        raise ValueError("OFFLINE_RL_ARTIFACT_FEATURE_CONTRACT_MISMATCH")
    model = _network(feature_count)
    model.load_state_dict(payload["stateDict"])
    model.eval()
    return metadata, payload, model


def predict_offline_cql(
    request: OfflinePredictRequest,
    settings: Settings,
) -> OfflinePredictResult:
    metadata, payload, model = _safe_artifact(request.policy_version, settings)
    status = str(metadata.get("status", ""))
    if status not in {"evaluated", "rejected"}:
        raise ValueError("OFFLINE_RL_POLICY_STATUS_INVALID")
    if status == "rejected" and not request.allow_rejected_shadow:
        raise ValueError("OFFLINE_RL_REJECTED_POLICY_REQUIRES_SHADOW_OPT_IN")
    feature_count = int(metadata.get("featureCount", 0))
    if len(request.features) != feature_count:
        raise ValueError("OFFLINE_RL_FEATURE_COUNT_MISMATCH")
    mean = np.asarray(payload["normalizationMean"], dtype=np.float32)
    standard = np.asarray(payload["normalizationStd"], dtype=np.float32)
    state = (
        (np.asarray([request.features], dtype=np.float32) - mean) / standard
    ).astype(np.float32)
    reward_scale = float(payload["rewardScale"])
    q_scaled = _q_numpy(model, state)
    probabilities = _softmax(q_scaled)[0]
    q_returns = q_scaled[0] / reward_scale
    action = int(np.argmax(probabilities))
    return OfflinePredictResult(
        policy_version=request.policy_version,
        action=action,
        action_name=ACTION_NAMES[action],
        confidence=float(probabilities[action]),
        probabilities={
            ACTION_NAMES[index]: float(value)
            for index, value in enumerate(probabilities)
        },
        q_values={
            ACTION_NAMES[index]: float(value)
            for index, value in enumerate(q_returns)
        },
        status=status,
    )
