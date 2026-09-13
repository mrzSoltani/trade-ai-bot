from __future__ import annotations

from datetime import datetime, timezone
import math
import re
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class RlTrainRequest(BaseModel):
    run_id: str = Field(min_length=1, max_length=120)
    symbol: str = Field(min_length=3, max_length=20)
    timeframe: str = Field(min_length=1, max_length=10)
    features: list[list[float]] = Field(min_length=500, max_length=100_000)
    prices: list[float] = Field(min_length=500, max_length=100_000)
    feature_names: list[str] | None = None
    timestamps: list[str] | None = None
    temporal_episode_contract_version: Literal[
        "source-window-and-exact-m1-contiguity-v1"
    ] | None = None
    episode_ids: list[str] | None = Field(
        default=None, min_length=500, max_length=100_000
    )
    next_is_contiguous: list[bool] | None = Field(
        default=None, min_length=500, max_length=100_000
    )
    # A policy may advise the Unified coordinator only when it was trained on
    # the exact same point-in-time state/action/reward contract. Legacy M15
    # policies remain loadable for historical research but cannot be mistaken
    # for a compatible Unified critic.
    policy_contract_version: str = Field(
        default="legacy-technical-rl-v1", min_length=1, max_length=120
    )
    state_version: str | None = Field(default=None, max_length=120)
    label_contract_version: str | None = Field(default=None, max_length=180)
    cost_model_version: str | None = Field(default=None, max_length=180)
    action_contract_version: str | None = Field(default=None, max_length=120)
    reward_contract_version: str | None = Field(default=None, max_length=120)
    feature_set_hash: str | None = Field(default=None, max_length=64)
    dataset_lineage: str | None = Field(default=None, max_length=180)
    # Mature broker-demo outcomes are an optional supervised warm-start. They
    # never replace chronological RL training or validation and therefore
    # cannot bypass the policy quality gate.
    demo_features: list[list[float]] | None = Field(default=None, max_length=5_000)
    demo_actions: list[int] | None = Field(default=None, max_length=5_000)
    demo_rewards: list[float] | None = Field(default=None, max_length=5_000)
    demo_sample_weights: list[float] | None = Field(default=None, max_length=5_000)
    demo_transaction_costs: list[float] | None = Field(default=None, max_length=5_000)
    demo_timestamps: list[str] | None = Field(default=None, max_length=5_000)
    demo_reward_detail_contract_version: Literal[
        "unified-demo-exit-outcome-speed-reward-v2",
        "unified-demo-fast-profit-target-and-explicit-weight-v3",
    ] | None = None
    algorithm: Literal["ppo", "dqn"] = "ppo"
    train_steps: int = Field(default=10_000, ge=1_000, le=500_000)
    validation_split: float = Field(default=0.2, gt=0.05, lt=0.5)

    # Execution-friction values are return fractions. For example, 0.0001 is
    # one basis point. A supplied spread is charged as half-spread per one-way
    # unit of turnover and a complete spread on a full long/short reversal.
    transaction_cost: float = Field(default=0.0001, ge=0.0, le=0.05)
    transaction_costs: list[float] | None = Field(
        default=None,
        min_length=500,
        max_length=100_000,
    )
    spreads: list[float] | None = Field(
        default=None,
        min_length=500,
        max_length=100_000,
    )

    # The action remains discrete. Sizing controls the magnitude of the long
    # and short target selected by those actions.
    position_size: float = Field(default=1.0, gt=0.0, le=5.0)
    position_sizes: list[float] | None = Field(
        default=None,
        min_length=500,
        max_length=100_000,
    )
    max_position_size: float = Field(default=5.0, gt=0.0, le=10.0)
    drawdown_limit: float = Field(default=0.20, gt=0.0, le=1.0)
    reward_scale: float = Field(default=100.0, gt=0.0, le=10_000.0)
    downside_penalty: float = Field(default=0.50, ge=0.0, le=20.0)
    drawdown_penalty: float = Field(default=1.0, ge=0.0, le=20.0)
    turnover_penalty: float = Field(default=0.001, ge=0.0, le=1.0)
    episode_steps: int | None = Field(default=None, ge=100, le=50_000)
    random_episode_starts: bool = True
    walk_forward_folds: int = Field(default=3, ge=1, le=10)
    seed: int = Field(default=42, ge=0, le=2_147_483_647)

    @model_validator(mode="after")
    def validate_shapes_and_values(self) -> "RlTrainRequest":
        length = len(self.prices)
        if len(self.features) != length:
            raise ValueError("FEATURE_PRICE_LENGTH_MISMATCH")
        if len({len(row) for row in self.features}) != 1:
            raise ValueError("FEATURE_DIMENSION_MISMATCH")
        if not all(math.isfinite(value) and value > 0 for value in self.prices):
            raise ValueError("PRICES_MUST_BE_POSITIVE_AND_FINITE")
        if not all(
            math.isfinite(value)
            for row in self.features
            for value in row
        ):
            raise ValueError("FEATURES_MUST_BE_FINITE")
        feature_count = len(self.features[0])
        if self.feature_names is not None and len(self.feature_names) != feature_count:
            raise ValueError("FEATURE_NAME_COUNT_MISMATCH")
        if self.timestamps is not None and len(self.timestamps) != length:
            raise ValueError("TIMESTAMP_LENGTH_MISMATCH")
        parsed_timestamps: list[datetime] | None = None
        if self.timestamps is not None:
            try:
                parsed_timestamps = []
                for value in self.timestamps:
                    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
                    if parsed.tzinfo is None:
                        parsed = parsed.replace(tzinfo=timezone.utc)
                    parsed_timestamps.append(parsed.astimezone(timezone.utc))
            except (AttributeError, ValueError) as error:
                raise ValueError("TIMESTAMP_INVALID") from error
            if any(
                following < current
                for current, following in zip(
                    parsed_timestamps,
                    parsed_timestamps[1:],
                )
            ):
                raise ValueError("TIMESTAMPS_MUST_BE_CHRONOLOGICAL")
        if self.policy_contract_version == "unified-rl-entry-policy-v1":
            if self.timeframe.upper() != "M1":
                raise ValueError("UNIFIED_RL_TIMEFRAME_MUST_BE_M1")
            required_contracts = {
                "STATE_VERSION": self.state_version,
                "LABEL_CONTRACT_VERSION": self.label_contract_version,
                "COST_MODEL_VERSION": self.cost_model_version,
                "ACTION_CONTRACT_VERSION": self.action_contract_version,
                "REWARD_CONTRACT_VERSION": self.reward_contract_version,
                "DATASET_LINEAGE": self.dataset_lineage,
                "TEMPORAL_EPISODE_CONTRACT_VERSION": (
                    self.temporal_episode_contract_version
                ),
            }
            missing = [
                name for name, value in required_contracts.items()
                if value is None or not value.strip()
            ]
            if missing:
                raise ValueError(
                    "UNIFIED_RL_CONTRACT_METADATA_MISSING:"
                    + ",".join(missing)
                )
            if self.action_contract_version != "target-position-5-v1":
                raise ValueError("UNIFIED_RL_ACTION_CONTRACT_MISMATCH")
            if self.reward_contract_version != "net-return-dd-turnover-v1":
                raise ValueError("UNIFIED_RL_REWARD_CONTRACT_MISMATCH")
            if self.feature_set_hash is None or re.fullmatch(
                r"[0-9a-f]{64}", self.feature_set_hash
            ) is None:
                raise ValueError("UNIFIED_RL_FEATURE_SET_HASH_INVALID")
            if self.episode_ids is None or self.next_is_contiguous is None:
                raise ValueError("UNIFIED_RL_TEMPORAL_EPISODES_MISSING")
            if self.timestamps is None:
                raise ValueError("UNIFIED_RL_TIMESTAMPS_MISSING")
        temporal_values = (self.episode_ids, self.next_is_contiguous)
        if any(value is not None for value in temporal_values):
            if any(value is None for value in temporal_values):
                raise ValueError("TEMPORAL_EPISODE_FIELDS_MUST_BE_SUPPLIED_TOGETHER")
            assert self.episode_ids is not None
            assert self.next_is_contiguous is not None
            if len(self.episode_ids) != length or len(self.next_is_contiguous) != length:
                raise ValueError("TEMPORAL_EPISODE_LENGTH_MISMATCH")
            if any(not value.strip() for value in self.episode_ids):
                raise ValueError("TEMPORAL_EPISODE_ID_INVALID")
            if self.next_is_contiguous[-1]:
                raise ValueError("FINAL_TRANSITION_MUST_NOT_BE_CONTIGUOUS")
            for index in range(length - 1):
                same_episode = self.episode_ids[index] == self.episode_ids[index + 1]
                if self.next_is_contiguous[index] != same_episode:
                    raise ValueError("TEMPORAL_EPISODE_CONTINUITY_MISMATCH")
                if not same_episode or self.timestamps is None:
                    continue
                assert parsed_timestamps is not None
                current = parsed_timestamps[index]
                following = parsed_timestamps[index + 1]
                if (following - current).total_seconds() != 60:
                    raise ValueError("TEMPORAL_EPISODE_TIMESTAMP_GAP")
        for name, values in (
            ("TRANSACTION_COST", self.transaction_costs),
            ("SPREAD", self.spreads),
            ("POSITION_SIZE", self.position_sizes),
        ):
            if values is None:
                continue
            if len(values) != length:
                raise ValueError(f"{name}_LENGTH_MISMATCH")
            if not all(math.isfinite(value) and value >= 0 for value in values):
                raise ValueError(f"{name}_MUST_BE_NON_NEGATIVE_AND_FINITE")
        if self.position_sizes is not None and any(
            value > self.max_position_size for value in self.position_sizes
        ):
            raise ValueError("POSITION_SIZE_EXCEEDS_MAXIMUM")
        if self.position_size > self.max_position_size:
            raise ValueError("POSITION_SIZE_EXCEEDS_MAXIMUM")
        demo_values = (
            self.demo_features,
            self.demo_actions,
            self.demo_rewards,
            self.demo_sample_weights,
            self.demo_transaction_costs,
            self.demo_timestamps,
        )
        if any(value is not None for value in demo_values):
            if any(value is None for value in demo_values):
                raise ValueError("DEMO_REPLAY_FIELDS_MUST_BE_SUPPLIED_TOGETHER")
            assert self.demo_features is not None
            assert self.demo_actions is not None
            assert self.demo_rewards is not None
            assert self.demo_sample_weights is not None
            assert self.demo_transaction_costs is not None
            assert self.demo_timestamps is not None
            demo_length = len(self.demo_features)
            if not (
                len(self.demo_actions)
                == len(self.demo_rewards)
                == len(self.demo_sample_weights)
                == len(self.demo_transaction_costs)
                == len(self.demo_timestamps)
                == demo_length
            ):
                raise ValueError("DEMO_REPLAY_LENGTH_MISMATCH")
            if any(
                not isinstance(value, str) or not value.strip()
                for value in self.demo_timestamps
            ):
                raise ValueError("DEMO_REPLAY_TIMESTAMPS_INVALID")
            if any(len(row) != feature_count for row in self.demo_features):
                raise ValueError("DEMO_REPLAY_FEATURE_DIMENSION_MISMATCH")
            if not all(
                math.isfinite(value)
                for row in self.demo_features
                for value in row
            ):
                raise ValueError("DEMO_REPLAY_FEATURES_MUST_BE_FINITE")
            if any(action not in (0, 1, 2, 3, 4) for action in self.demo_actions):
                raise ValueError("DEMO_REPLAY_ACTION_OUT_OF_RANGE")
            if not all(math.isfinite(value) for value in self.demo_rewards):
                raise ValueError("DEMO_REPLAY_REWARDS_MUST_BE_FINITE")
            if not all(
                math.isfinite(value) and 0.5 <= value <= 1.5
                for value in self.demo_sample_weights
            ):
                raise ValueError(
                    "DEMO_REPLAY_SAMPLE_WEIGHTS_MUST_BE_FINITE_AND_BOUNDED"
                )
            if not all(
                math.isfinite(value) and value >= 0
                for value in self.demo_transaction_costs
            ):
                raise ValueError("DEMO_REPLAY_COSTS_MUST_BE_NON_NEGATIVE_AND_FINITE")
        return self


class RlTrainResult(BaseModel):
    run_id: str
    policy_version: str
    status: Literal["evaluated", "rejected"]
    metrics: dict[str, float]
    artifact_path: str | None = None
    research_only: bool = True
    rejection_reasons: list[str] = Field(default_factory=list)


class RlPredictRequest(BaseModel):
    policy_version: str | None = Field(default=None, min_length=1, max_length=180)
    exploration: bool = False
    features: list[float] = Field(min_length=1, max_length=500)
    position: float = Field(default=0.0, ge=-10.0, le=10.0)
    unrealized_return: float = Field(default=0.0, ge=-10.0, le=10.0)
    equity_return: float = Field(default=0.0, ge=-10.0, le=10.0)
    drawdown: float = Field(default=0.0, ge=0.0, le=1.0)
    episode_progress: float = Field(default=0.0, ge=0.0, le=1.0)
    friction: float = Field(default=0.0, ge=0.0, le=1.0)
    position_size: float = Field(default=1.0, ge=0.0, le=10.0)

    @model_validator(mode="after")
    def validate_feature_values(self) -> "RlPredictRequest":
        if not all(math.isfinite(value) for value in self.features):
            raise ValueError("FEATURES_MUST_BE_FINITE")
        return self


class RlPredictResult(BaseModel):
    policy_version: str
    algorithm: Literal["ppo", "dqn"]
    action: int = Field(ge=0, le=4)
    action_name: Literal["hold", "target_long", "target_short", "target_flat", "reduce_half"]
    confidence: float = Field(ge=0.0, le=1.0)
    probabilities: dict[str, float]
    status: Literal["evaluated", "approved_for_research", "rejected"]
    research_only: bool = True
    execution_allowed: bool = False
