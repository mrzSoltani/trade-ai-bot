from __future__ import annotations

from datetime import datetime, timezone
import math
import re
from typing import Literal

from pydantic import BaseModel, Field, model_validator


OFFLINE_TRANSITION_CONTRACT = "pit-terminal-demo-trade-transition-v1"
OFFLINE_ACTION_CONTRACT = "directional-three-hold-zero-v1"
OFFLINE_ALGORITHM = "discrete-cql-terminal-v1"
GRPO_READINESS_CONTRACT = "grpo-grouped-counterfactual-readiness-v1"


def _utc(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


class OfflineTransition(BaseModel):
    transition_id: str = Field(min_length=8, max_length=200)
    source_signal_id: str = Field(min_length=1, max_length=160)
    state_timestamp: str
    closed_at: str
    next_state_timestamp: str
    label_available_at: str
    state: list[float] = Field(min_length=1, max_length=500)
    next_state: list[float] = Field(min_length=1, max_length=500)
    # Only genuinely executed directional broker-demo actions are logged.
    # Hold remains an exact zero-return baseline in the CQL policy and is not
    # misrepresented as a broker observation.
    action: Literal[1, 2]
    reward: float = Field(ge=-1.0, le=1.0)
    behavior_probability: float = Field(ge=0.001, le=1.0)
    actual_cost_return: float = Field(ge=0.0, le=1.0)
    done: Literal[True] = True

    @model_validator(mode="after")
    def validate_point_in_time_transition(self) -> "OfflineTransition":
        if len(self.state) != len(self.next_state):
            raise ValueError("OFFLINE_RL_STATE_DIMENSION_MISMATCH")
        if not all(math.isfinite(value) for value in (*self.state, *self.next_state)):
            raise ValueError("OFFLINE_RL_STATE_MUST_BE_FINITE")
        state_at = _utc(self.state_timestamp)
        closed_at = _utc(self.closed_at)
        next_at = _utc(self.next_state_timestamp)
        available_at = _utc(self.label_available_at)
        if not state_at < closed_at <= next_at <= available_at:
            raise ValueError("OFFLINE_RL_POINT_IN_TIME_ORDER_INVALID")
        return self


class OfflineTrainRequest(BaseModel):
    run_id: str = Field(min_length=1, max_length=120)
    symbol: str = Field(min_length=3, max_length=20)
    timeframe: Literal["M1"] = "M1"
    transitions: list[OfflineTransition] = Field(default_factory=list, max_length=5_000)
    feature_names: list[str] = Field(min_length=1, max_length=500)
    state_version: str = Field(min_length=1, max_length=120)
    feature_set_hash: str = Field(min_length=64, max_length=64)
    dataset_lineage: str = Field(min_length=64, max_length=64)
    transition_contract_version: Literal[
        "pit-terminal-demo-trade-transition-v1"
    ] = OFFLINE_TRANSITION_CONTRACT
    action_contract_version: Literal[
        "directional-three-hold-zero-v1"
    ] = OFFLINE_ACTION_CONTRACT
    reward_contract_version: str = Field(min_length=1, max_length=180)
    behavior_probability_source: Literal[
        "logged_model_probability_at_decision"
    ] = "logged_model_probability_at_decision"
    minimum_transitions: int = Field(default=60, ge=30, le=5_000)
    minimum_action_samples: int = Field(default=10, ge=3, le=1_000)
    minimum_independent_days: int = Field(default=3, ge=2, le=90)
    epochs: int = Field(default=120, ge=1, le=1_000)
    batch_size: int = Field(default=64, ge=8, le=1_024)
    learning_rate: float = Field(default=3e-4, gt=0.0, le=0.1)
    conservative_alpha: float = Field(default=0.5, ge=0.0, le=20.0)
    reward_scale: float = Field(default=100.0, gt=0.0, le=10_000.0)
    seed: int = Field(default=42, ge=0, le=2_147_483_647)

    @model_validator(mode="after")
    def validate_contract(self) -> "OfflineTrainRequest":
        if re.fullmatch(r"[0-9a-f]{64}", self.feature_set_hash) is None:
            raise ValueError("OFFLINE_RL_FEATURE_SET_HASH_INVALID")
        if re.fullmatch(r"[0-9a-f]{64}", self.dataset_lineage) is None:
            raise ValueError("OFFLINE_RL_DATASET_LINEAGE_INVALID")
        if len(set(self.feature_names)) != len(self.feature_names):
            raise ValueError("OFFLINE_RL_FEATURE_NAMES_DUPLICATED")
        if any(
            len(transition.state) != len(self.feature_names)
            for transition in self.transitions
        ):
            raise ValueError("OFFLINE_RL_FEATURE_DIMENSION_MISMATCH")
        identifiers = [transition.transition_id for transition in self.transitions]
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("OFFLINE_RL_TRANSITION_IDS_DUPLICATED")
        return self


class OfflineTrainResult(BaseModel):
    run_id: str
    policy_version: str = ""
    status: Literal["evaluated", "rejected", "blocked"]
    detail: str
    metrics: dict[str, float]
    readiness: dict[str, object]
    grpo_readiness: dict[str, object]
    artifact_path: str | None = None
    research_only: bool = True
    shadow_only: bool = True
    execution_allowed: bool = False


class OfflinePredictRequest(BaseModel):
    policy_version: str = Field(min_length=1, max_length=180)
    features: list[float] = Field(min_length=1, max_length=500)
    allow_rejected_shadow: bool = False

    @model_validator(mode="after")
    def validate_features(self) -> "OfflinePredictRequest":
        if not all(math.isfinite(value) for value in self.features):
            raise ValueError("OFFLINE_RL_FEATURES_MUST_BE_FINITE")
        return self


class OfflinePredictResult(BaseModel):
    policy_version: str
    algorithm: Literal["discrete-cql-terminal-v1"] = OFFLINE_ALGORITHM
    action: Literal[0, 1, 2]
    action_name: Literal["hold", "target_long", "target_short"]
    confidence: float = Field(ge=0.0, le=1.0)
    probabilities: dict[str, float]
    q_values: dict[str, float]
    status: Literal["evaluated", "rejected"]
    research_only: bool = True
    shadow_only: bool = True
    execution_allowed: bool = False

