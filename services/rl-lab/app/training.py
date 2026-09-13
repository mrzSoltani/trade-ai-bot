from __future__ import annotations

from datetime import datetime, timezone
import json

import numpy as np

from .agents.dqn_agent import create_dqn_agent
from .agents.ppo_agent import create_ppo_agent
from .config import Settings
from .data.dataset_loader import load_arrays
from .envs.forex_trading_env import ForexTradingEnv
from .evaluation.backtest_policy import (
    aggregate_episode_metrics,
    run_policy_contiguous_episodes,
)
from .evaluation.walk_forward_eval import evaluate_walk_forward_policy
from .quality_gate import evaluate_policy_quality
from .resource_control import configure_torch_runtime
from .storage.mongo_logger import MongoRlLogger
from .temporal_split import (
    TEMPORAL_SPLIT_CONTRACT_VERSION,
    ChronologicalSplitPlan,
    TemporalRange,
    TemporalSplitError,
    build_chronological_split_plan,
)
from .training_schemas import RlTrainRequest, RlTrainResult


def _array_or_constant(
    values: list[float] | None,
    constant: float,
    length: int,
) -> np.ndarray:
    if values is None:
        return np.full(length, constant, dtype=np.float64)
    return np.asarray(values, dtype=np.float64)


def _prefixed(metrics: dict[str, float], prefix: str) -> dict[str, float]:
    return {f"{prefix}{key}": float(value) for key, value in metrics.items()}


def _continuity_slice(
    continuity: np.ndarray,
    start: int,
    end: int,
) -> np.ndarray:
    result = np.asarray(continuity[start:end], dtype=bool).copy()
    if len(result):
        result[-1] = False
    return result


def _partition_environment(
    *,
    value: TemporalRange,
    features: np.ndarray,
    prices: np.ndarray,
    transaction_costs: np.ndarray,
    spreads: np.ndarray,
    position_sizes: np.ndarray,
    next_is_contiguous: np.ndarray,
    settings: Settings,
    request: RlTrainRequest,
    max_steps: int,
    drawdown_limit: float,
    random_start: bool = False,
    friction_multiplier: float = 1.0,
) -> ForexTradingEnv:
    """Create one environment without exposing rows from another evidence role."""

    return ForexTradingEnv(
        features[value.start : value.end],
        prices[value.start : value.end],
        initial_balance=settings.rl_initial_balance,
        transaction_costs=(
            transaction_costs[value.start : value.end] * friction_multiplier
        ),
        spreads=spreads[value.start : value.end] * friction_multiplier,
        position_sizes=position_sizes[value.start : value.end],
        next_is_contiguous=_continuity_slice(
            next_is_contiguous,
            value.start,
            value.end,
        ),
        max_position_size=request.max_position_size,
        max_steps=min(max_steps, value.samples - 1),
        random_start=random_start,
        drawdown_limit=drawdown_limit,
        reward_scale=request.reward_scale,
        downside_penalty=request.downside_penalty,
        drawdown_penalty=request.drawdown_penalty,
        turnover_penalty=request.turnover_penalty,
    )


def _pretrain_from_demo(
    agent,
    request: RlTrainRequest,
    *,
    cutoff_timestamp: str | None,
) -> tuple[int, float]:
    """Warm-start a policy from mature demo labels without touching holdout data.

    Demo actions are outcome-derived target labels (long/short/flat), not a
    claim that the broker action was optimal. A small supervised pass gives PPO
    or DQN a useful initialization; normal environment learning and all quality
    gates still run afterwards.
    """
    if (
        not request.demo_features
        or len(request.demo_features) < 5
        or not request.demo_timestamps
        or not cutoff_timestamp
    ):
        return 0, 0.0

    try:
        cutoff = datetime.fromisoformat(
            cutoff_timestamp.replace("Z", "+00:00")
        )
    except ValueError:
        return 0, 0.0
    if cutoff.tzinfo is None:
        cutoff = cutoff.replace(tzinfo=timezone.utc)
    eligible_indices: list[int] = []
    for index, value in enumerate(request.demo_timestamps):
        if not isinstance(value, str) or not value.strip():
            continue
        try:
            parsed = _parse_utc(value)
        except ValueError:
            continue
        if parsed <= cutoff:
            eligible_indices.append(index)
    if len(eligible_indices) < 5:
        return 0, 0.0

    import torch
    import torch.nn.functional as functional

    features = np.asarray(
        [request.demo_features[index] for index in eligible_indices],
        dtype=np.float32,
    )
    actions = np.asarray(
        [request.demo_actions[index] for index in eligible_indices],
        dtype=np.int64,
    )
    weights = np.asarray(
        [request.demo_sample_weights[index] for index in eligible_indices],
        dtype=np.float32,
    )
    costs = np.asarray(
        [request.demo_transaction_costs[index] for index in eligible_indices],
        dtype=np.float32,
    )
    portfolio_state = np.zeros((len(features), 7), dtype=np.float32)
    portfolio_state[:, 5] = costs
    portfolio_state[:, 6] = float(request.position_size)
    observations = np.concatenate([features, portfolio_state], axis=1)

    device = agent.device
    optimizer = agent.policy.optimizer
    rng = np.random.default_rng(request.seed)
    batch_size = min(128, len(observations))
    # The worker supplies explicit positive bounded supervision weights after
    # relabeling slow/no-opportunity outcomes to target-flat. Never derive
    # strength from abs(reward): doing so would reinforce a bad direction more
    # strongly when its signed reward becomes more negative.
    losses: list[float] = []
    agent.policy.set_training_mode(True)
    for _ in range(5):
        indices = rng.permutation(len(observations))
        for start in range(0, len(indices), batch_size):
            batch = indices[start : start + batch_size]
            batch_observations = torch.as_tensor(
                observations[batch], dtype=torch.float32, device=device
            )
            batch_actions = torch.as_tensor(
                actions[batch], dtype=torch.long, device=device
            )
            batch_weights = torch.as_tensor(
                weights[batch], dtype=torch.float32, device=device
            )
            optimizer.zero_grad()
            if request.algorithm == "ppo":
                distribution = agent.policy.get_distribution(batch_observations)
                log_probability = distribution.log_prob(batch_actions)
                entropy = distribution.entropy()
                loss = -(batch_weights * log_probability).mean() - (
                    0.001 * entropy.mean()
                )
            else:
                q_values = agent.q_net(batch_observations)
                per_sample = functional.cross_entropy(
                    q_values, batch_actions, reduction="none"
                )
                loss = (batch_weights * per_sample).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.policy.parameters(), 0.5)
            optimizer.step()
            losses.append(float(loss.detach().cpu().item()))
    return len(observations), float(np.mean(losses)) if losses else 0.0


def _parse_utc(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return (
        parsed.replace(tzinfo=timezone.utc)
        if parsed.tzinfo is None
        else parsed.astimezone(timezone.utc)
    )


def _episode_document(
    *,
    episode_id: str,
    policy_version: str,
    request: RlTrainRequest,
    metrics: dict[str, float],
    evaluation_type: str,
    fold: int | None = None,
) -> dict[str, object]:
    now = datetime.now(timezone.utc)
    return {
        "episodeId": episode_id,
        "policyVersion": policy_version,
        "symbol": request.symbol,
        "timeframe": request.timeframe,
        "startedAt": now,
        "finishedAt": now,
        "initialBalance": metrics.get("initial_balance", 0.0),
        "finalBalance": metrics.get("final_balance", 0.0),
        "totalReward": metrics.get("total_reward", 0.0),
        "totalReturn": metrics.get("total_return", 0.0),
        "maxDrawdown": metrics.get("max_drawdown", 0.0),
        "turnover": metrics.get("turnover", 0.0),
        "numberOfTrades": int(metrics.get("number_of_trades", 0.0)),
        "winRate": metrics.get("win_rate", 0.0),
        "steps": int(metrics.get("steps", 0.0)),
        "config": {
            "evaluationType": evaluation_type,
            "fold": fold,
            "researchOnly": True,
            "executionAllowed": False,
        },
    }


def train_research_policy(
    request: RlTrainRequest,
    settings: Settings,
) -> RlTrainResult:
    import torch

    configure_torch_runtime(
        torch,
        settings.scientific_cpu_threads,
        settings.torch_num_interop_threads,
    )
    features, prices = load_arrays(request.features, request.prices)
    transaction_costs = _array_or_constant(
        request.transaction_costs,
        request.transaction_cost,
        len(prices),
    )
    spreads = _array_or_constant(request.spreads, 0.0, len(prices))
    position_sizes = _array_or_constant(
        request.position_sizes,
        request.position_size,
        len(prices),
    )
    if request.next_is_contiguous is None:
        next_is_contiguous = np.ones(len(prices), dtype=bool)
        next_is_contiguous[-1] = False
    else:
        next_is_contiguous = np.asarray(
            request.next_is_contiguous, dtype=bool
        )

    try:
        split_plan = build_chronological_split_plan(
            timestamps=request.timestamps,
            episode_ids=request.episode_ids,
            next_is_contiguous=next_is_contiguous,
            validation_fraction=request.validation_split,
        )
    except TemporalSplitError as error:
        return RlTrainResult(
            run_id=request.run_id,
            policy_version="",
            status="rejected",
            metrics={
                "samples": float(len(prices)),
                "temporal_split_contract_valid": 0.0,
                "quality_gate_passed": 0.0,
            },
            rejection_reasons=[str(error)],
        )

    train_range = split_plan.train
    selection_range = split_plan.selection_validation
    locked_range = split_plan.locked_holdout
    requested_episode_steps = request.episode_steps
    if requested_episode_steps is None:
        if request.random_episode_starts and settings.rl_random_episode_starts:
            requested_episode_steps = max(100, train_range.samples // 2)
        else:
            requested_episode_steps = train_range.samples - 1
    train_episode_steps = min(
        settings.rl_max_episode_steps,
        requested_episode_steps,
        train_range.samples - 1,
    )
    random_starts = (
        request.random_episode_starts
        and settings.rl_random_episode_starts
        and train_episode_steps < train_range.samples - 1
    )
    drawdown_limit = min(request.drawdown_limit, settings.rl_drawdown_limit)

    train_env = _partition_environment(
        value=train_range,
        features=features,
        prices=prices,
        transaction_costs=transaction_costs,
        spreads=spreads,
        position_sizes=position_sizes,
        next_is_contiguous=next_is_contiguous,
        settings=settings,
        request=request,
        max_steps=train_episode_steps,
        drawdown_limit=drawdown_limit,
        random_start=random_starts,
    )
    agent = (
        create_ppo_agent(train_env, seed=request.seed)
        if request.algorithm == "ppo"
        else create_dqn_agent(train_env, seed=request.seed)
    )
    demo_pretrain_samples = 0
    demo_pretrain_loss = 0.0
    demo_pretrain_failed = 0.0
    try:
        cutoff_timestamp = (
            request.timestamps[train_range.end - 1]
            if request.timestamps and train_range.samples > 0
            else None
        )
        demo_pretrain_samples, demo_pretrain_loss = _pretrain_from_demo(
            agent,
            request,
            cutoff_timestamp=cutoff_timestamp,
        )
    except Exception:
        # The demo journal is an optional warm-start. A library/API mismatch
        # must not prevent the independently valid historical RL run; the
        # metric makes the fallback explicit to operators.
        demo_pretrain_failed = 1.0
    agent.learn(total_timesteps=request.train_steps, progress_bar=False)
    # No optimizer step is permitted after this point. Selection diagnostics
    # use only the middle partition; the final frozen evaluation below consumes
    # the locked holdout exactly once and never feeds back into the optimizer.
    if hasattr(agent, "policy") and hasattr(agent.policy, "set_training_mode"):
        agent.policy.set_training_mode(False)

    selection_env = _partition_environment(
        value=selection_range,
        features=features,
        prices=prices,
        transaction_costs=transaction_costs,
        spreads=spreads,
        position_sizes=position_sizes,
        next_is_contiguous=next_is_contiguous,
        settings=settings,
        request=request,
        max_steps=settings.rl_max_episode_steps,
        drawdown_limit=drawdown_limit,
    )
    selection_validation_records = run_policy_contiguous_episodes(
        selection_env,
        agent,
        seed=request.seed,
    )
    selection_validation_metrics = aggregate_episode_metrics(
        selection_validation_records
    )

    folds = min(request.walk_forward_folds, settings.rl_walk_forward_folds)
    selection_walk_metrics, selection_walk_records = evaluate_walk_forward_policy(
        agent,
        features[selection_range.start : selection_range.end],
        prices[selection_range.start : selection_range.end],
        initial_balance=settings.rl_initial_balance,
        max_steps=settings.rl_max_episode_steps,
        transaction_costs=transaction_costs[
            selection_range.start : selection_range.end
        ],
        spreads=spreads[selection_range.start : selection_range.end],
        position_sizes=position_sizes[
            selection_range.start : selection_range.end
        ],
        next_is_contiguous=_continuity_slice(
            next_is_contiguous,
            selection_range.start,
            selection_range.end,
        ),
        folds=folds,
        drawdown_limit=drawdown_limit,
        reward_scale=request.reward_scale,
        downside_penalty=request.downside_penalty,
        drawdown_penalty=request.drawdown_penalty,
        turnover_penalty=request.turnover_penalty,
    )

    locked_env = _partition_environment(
        value=locked_range,
        features=features,
        prices=prices,
        transaction_costs=transaction_costs,
        spreads=spreads,
        position_sizes=position_sizes,
        next_is_contiguous=next_is_contiguous,
        settings=settings,
        request=request,
        max_steps=settings.rl_max_episode_steps,
        drawdown_limit=drawdown_limit,
    )
    locked_holdout_records = run_policy_contiguous_episodes(
        locked_env,
        agent,
        seed=request.seed,
    )
    locked_holdout_metrics = aggregate_episode_metrics(locked_holdout_records)

    stress_cost_multiplier = settings.rl_stress_cost_multiplier
    locked_stress_env = _partition_environment(
        value=locked_range,
        features=features,
        prices=prices,
        transaction_costs=transaction_costs,
        spreads=spreads,
        position_sizes=position_sizes,
        next_is_contiguous=next_is_contiguous,
        settings=settings,
        request=request,
        max_steps=settings.rl_max_episode_steps,
        drawdown_limit=drawdown_limit,
        friction_multiplier=stress_cost_multiplier,
    )
    locked_stress_records = run_policy_contiguous_episodes(
        locked_stress_env,
        agent,
        seed=request.seed,
    )
    locked_stress_metrics = aggregate_episode_metrics(locked_stress_records)

    policy_version = (
        f"rl-{request.algorithm}-{request.symbol}-{request.timeframe}-"
        f"{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S%f')}"
    )
    metrics: dict[str, float] = {
        **_prefixed(
            selection_validation_metrics,
            "selection_validation_",
        ),
        **_prefixed(
            selection_walk_metrics,
            "selection_walk_forward_",
        ),
        **_prefixed(locked_holdout_metrics, "locked_holdout_"),
        **_prefixed(locked_stress_metrics, "locked_holdout_stress_"),
        "samples": float(len(prices)),
        "train_samples": float(train_range.samples),
        "selection_validation_samples": float(selection_range.samples),
        "locked_holdout_samples": float(locked_range.samples),
        "purge_embargo_samples": float(split_plan.purged_samples),
        "train_transitions": float(split_plan.train_transitions),
        "selection_validation_transitions": float(
            split_plan.selection_transitions
        ),
        "locked_holdout_transitions": float(split_plan.locked_transitions),
        "temporal_split_contract_valid": 1.0,
        "locked_holdout_evaluated": 1.0,
        "train_episode_steps": float(train_episode_steps),
        "random_episode_starts": float(random_starts),
        "locked_holdout_stress_cost_multiplier": float(
            stress_cost_multiplier
        ),
        "demo_replay_samples": float(len(request.demo_features or [])),
        "demo_pretrain_samples": float(demo_pretrain_samples),
        "demo_pretrain_loss": float(demo_pretrain_loss),
        "demo_pretrain_failed": demo_pretrain_failed,
        "temporal_episode_count": float(len(set(request.episode_ids or []))),
        "temporal_contiguous_transitions": float(
            np.count_nonzero(next_is_contiguous)
        ),
    }
    quality_gate = evaluate_policy_quality(metrics, settings)
    policy_status = "evaluated" if quality_gate.passed else "rejected"
    metrics["quality_gate_passed"] = float(quality_gate.passed)
    metrics["quality_gate_rejection_count"] = float(
        len(quality_gate.rejection_reasons)
    )
    split_metadata = split_plan.metadata(request.timestamps or [])

    artifact = settings.artifacts_path / policy_version
    agent.save(str(artifact))
    artifact_path = str(artifact.with_suffix(".zip"))
    artifact_metadata_path = artifact.with_suffix(".metadata.json")
    artifact_metadata_path.write_text(
        json.dumps(
            {
                "policyVersion": policy_version,
                "status": policy_status,
                "researchOnly": True,
                "executionAllowed": False,
                "autoDeployAllowed": False,
                "qualityGate": {
                    "passed": quality_gate.passed,
                    "thresholds": quality_gate.thresholds,
                    "rejectionReasons": list(quality_gate.rejection_reasons),
                },
                "featureCount": int(features.shape[1]),
                "featureNames": request.feature_names or [],
                "policyContractVersion": request.policy_contract_version,
                "stateVersion": request.state_version,
                "labelContractVersion": request.label_contract_version,
                "costModelVersion": request.cost_model_version,
                "actionContractVersion": request.action_contract_version,
                "rewardContractVersion": request.reward_contract_version,
                "featureSetHash": request.feature_set_hash,
                "datasetLineage": request.dataset_lineage,
                "temporalEpisodeContractVersion": (
                    request.temporal_episode_contract_version
                ),
                "temporalSplitContractVersion": (
                    TEMPORAL_SPLIT_CONTRACT_VERSION
                ),
                "evaluationContract": split_metadata,
                "demoReplay": {
                    "samples": demo_pretrain_samples,
                    "supervisedWarmStart": bool(demo_pretrain_samples),
                    "failed": bool(demo_pretrain_failed),
                    "rewardDetailContractVersion": (
                        request.demo_reward_detail_contract_version
                    ),
                },
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    logger = MongoRlLogger(settings)
    persisted_episodes = 0
    policy_persisted = False
    try:
        for index, record in enumerate(selection_validation_records):
            persisted_episodes += int(logger.save_episode(_episode_document(
                episode_id=(
                    f"{policy_version}-selection-validation-{index + 1}"
                ),
                policy_version=policy_version,
                request=request,
                metrics=record,
                evaluation_type="selection_validation",
            )))
        for index, record in enumerate(locked_holdout_records):
            persisted_episodes += int(logger.save_episode(_episode_document(
                episode_id=f"{policy_version}-locked-holdout-{index + 1}",
                policy_version=policy_version,
                request=request,
                metrics=record,
                evaluation_type="locked_holdout",
            )))
        for index, record in enumerate(locked_stress_records):
            persisted_episodes += int(logger.save_episode(_episode_document(
                episode_id=(
                    f"{policy_version}-locked-holdout-stress-{index + 1}"
                ),
                policy_version=policy_version,
                request=request,
                metrics=record,
                evaluation_type="locked_holdout_stress",
            )))
        for index, record in enumerate(selection_walk_records):
            persisted_episodes += int(
                logger.save_episode(
                    _episode_document(
                        episode_id=(
                            f"{policy_version}-selection-walk-forward-{index + 1}"
                        ),
                        policy_version=policy_version,
                        request=request,
                        metrics=record,
                        evaluation_type="selection_walk_forward",
                        fold=int(record.get("fold", index)) + 1,
                    )
                )
            )

        policy_persisted = logger.save_policy(
            {
                "policyVersion": policy_version,
                "algorithm": request.algorithm,
                "artifactPath": artifact_path,
                "trainingConfig": {
                    "runId": request.run_id,
                    "symbol": request.symbol,
                    "timeframe": request.timeframe,
                    "samples": len(prices),
                    "featureCount": int(features.shape[1]),
                    "featureNames": request.feature_names or [],
                    "policyContractVersion": request.policy_contract_version,
                    "stateVersion": request.state_version,
                    "labelContractVersion": request.label_contract_version,
                    "costModelVersion": request.cost_model_version,
                    "actionContractVersion": request.action_contract_version,
                    "rewardContractVersion": request.reward_contract_version,
                    "featureSetHash": request.feature_set_hash,
                    "datasetLineage": request.dataset_lineage,
                    "temporalEpisodeContractVersion": (
                        request.temporal_episode_contract_version
                    ),
                    "temporalEpisodes": len(set(request.episode_ids or [])),
                    "demoReplaySamples": demo_pretrain_samples,
                    "demoReplaySupervisedWarmStart": bool(demo_pretrain_samples),
                    "demoRewardDetailContractVersion": (
                        request.demo_reward_detail_contract_version
                    ),
                    "timestampStart": request.timestamps[0] if request.timestamps else None,
                    "timestampEnd": request.timestamps[-1] if request.timestamps else None,
                    "trainSamples": train_range.samples,
                    "selectionValidationSamples": selection_range.samples,
                    "lockedHoldoutSamples": locked_range.samples,
                    "purgeEmbargoSamples": split_plan.purged_samples,
                    "temporalSplitContractVersion": (
                        TEMPORAL_SPLIT_CONTRACT_VERSION
                    ),
                    "evaluationContract": split_metadata,
                    "trainSteps": request.train_steps,
                    "episodeSteps": train_episode_steps,
                    "randomEpisodeStarts": random_starts,
                    "positionSizing": (
                        "per_step"
                        if request.position_sizes is not None
                        else "constant_target"
                    ),
                    "transactionCosts": (
                        "per_step"
                        if request.transaction_costs is not None
                        else request.transaction_cost
                    ),
                    "spreadsSupplied": request.spreads is not None,
                    "drawdownLimit": drawdown_limit,
                    "rewardScale": request.reward_scale,
                    "downsidePenalty": request.downside_penalty,
                    "drawdownPenalty": request.drawdown_penalty,
                    "turnoverPenalty": request.turnover_penalty,
                    "researchOnly": True,
                    "executionAllowed": False,
                },
                "evaluationMetrics": metrics,
                "qualityGate": {
                    "passed": quality_gate.passed,
                    "thresholds": quality_gate.thresholds,
                    "rejectionReasons": list(quality_gate.rejection_reasons),
                    "evaluatedAt": datetime.now(timezone.utc),
                },
                "rejectionReasons": list(quality_gate.rejection_reasons),
                "status": policy_status,
                "autoDeployAllowed": False,
                "createdAt": datetime.now(timezone.utc),
            }
        )
    finally:
        logger.close()

    metrics["mongo_policy_persisted"] = float(policy_persisted)
    metrics["mongo_episodes_persisted"] = float(persisted_episodes)
    return RlTrainResult(
        run_id=request.run_id,
        policy_version=policy_version,
        status=policy_status,
        metrics=metrics,
        artifact_path=artifact_path,
        rejection_reasons=list(quality_gate.rejection_reasons),
    )
