from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


Strategy = Literal[
    "standard",
    "fast_scalp",
    "rl_demo",
    "unified_candidate",
    "unified_learning_canary",
]
ModelStatus = Literal[
    "approved",
    "deployed",
    "evaluated",
    "approved_for_research",
    "trained_demo_candidate",
    "rejected_exploration",
    "rejected_learning_canary",
]


class OrderPlanRequest(BaseModel):
    signal_id: str = Field(min_length=1, max_length=100)
    symbol: str = Field(min_length=3, max_length=20)
    direction: Literal["buy", "sell"]
    atr: float = Field(gt=0)
    risk_distance: float | None = Field(default=None, gt=0)
    target_distance: float | None = Field(default=None, gt=0)
    execution_plan_contract_version: str | None = Field(
        default=None,
        max_length=80,
    )
    confidence: float = Field(ge=0, le=1)
    model_version: str = Field(min_length=1, max_length=180)
    model_status: ModelStatus
    is_news_blackout: bool = False
    market_data_age_seconds: float = Field(default=0, ge=0)
    news_data_age_seconds: float | None = Field(default=None, ge=0)
    news_required: bool = False
    strategy: Strategy = "standard"
    training_symbol: str | None = Field(default=None, max_length=24)
    coordinator_bundle_id: str | None = Field(default=None, max_length=180)
    source_model_versions: dict[str, str] | None = None
    source_model_versions_hash: str | None = Field(
        default=None,
        pattern=r"^[a-f0-9]{64}$",
    )
    decision_key: str | None = Field(
        default=None,
        min_length=16,
        max_length=256,
        pattern=r"^[A-Za-z0-9_.:+-]+$",
    )
    feature_vector_hash: str | None = Field(
        default=None,
        pattern=r"^[a-f0-9]{64}$",
    )
    state_version: Literal["unified-market-v7"] | None = None
    feature_count: int | None = Field(default=None, ge=1, le=512)
    training_scope_contract: Literal["single-symbol-supervised-v1"] | None = None
    experience_use: Literal["explicit_tagged_experience_only"] | None = None

    @field_validator("symbol")
    @classmethod
    def normalize_symbol(cls, value: str) -> str:
        return value.strip().upper()

    @field_validator("training_symbol")
    @classmethod
    def normalize_training_symbol(cls, value: str | None) -> str | None:
        return value.strip().upper() if isinstance(value, str) else value


class BrokerMinimumDistanceLineage(BaseModel):
    contract_version: Literal["broker-minimum-distance-lineage-v1"]
    broker_symbol: str = Field(min_length=1, max_length=64)
    stops_level: int = Field(ge=0)
    point: float = Field(gt=0)
    broker_minimum_distance_price: float = Field(ge=0)
    observed_at: datetime
    metadata_version: Literal["mt5-symbol-info-runtime-v1"]
    provenance: Literal[
        "MetaTrader5.symbol_info.trade_stops_level_x_point"
    ]

    @model_validator(mode="after")
    def validate_exact_distance(self) -> "BrokerMinimumDistanceLineage":
        expected = self.stops_level * self.point
        tolerance = max(1e-12, abs(expected) * 1e-9)
        if abs(self.broker_minimum_distance_price - expected) > tolerance:
            raise ValueError(
                "broker minimum must equal trade_stops_level * point"
            )
        return self


class OrderPlanResponse(BaseModel):
    accepted: bool
    blocked: bool
    block_reasons: list[str] = Field(default_factory=list)
    signal_id: str
    symbol: str
    broker_symbol: str | None = None
    direction: Literal["buy", "sell"]
    lot: float | None = None
    entry_price: float | None = None
    stop_loss: float | None = None
    take_profit: float | None = None
    spread_points: float | None = None
    risk_budget: float | None = None
    estimated_stop_risk: float | None = None
    effective_risk_reward: float | None = None
    execution_plan_contract_version: str | None = None
    planned_risk_distance: float | None = None
    planned_target_distance: float | None = None
    broker_minimum_distance_lineage: BrokerMinimumDistanceLineage | None = None
    model_version: str
    model_status: ModelStatus
    confidence: float
    strategy: Strategy = "standard"


class OrderRequest(BaseModel):
    execution_id: str = Field(pattern=r"^exec_v1_[a-f0-9]{32}$")
    signal_id: str = Field(min_length=1, max_length=100)
    symbol: str = Field(min_length=3, max_length=20)
    direction: Literal["buy", "sell"]
    lot: float = Field(gt=0, le=1)
    entry_type: Literal["market"] = "market"
    stop_loss: float = Field(gt=0)
    take_profit: float | None = Field(default=None, gt=0)
    risk_distance: float | None = Field(default=None, gt=0)
    target_distance: float | None = Field(default=None, gt=0)
    execution_plan_contract_version: str | None = Field(
        default=None,
        max_length=80,
    )
    confidence: float = Field(ge=0, le=1)
    model_version: str = Field(min_length=1, max_length=180)
    model_status: ModelStatus
    risk_check_passed: bool
    risk_authorization: str = Field(min_length=40, max_length=4096)
    is_news_blackout: bool = False
    market_data_age_seconds: float = Field(default=0, ge=0)
    news_data_age_seconds: float | None = Field(default=None, ge=0)
    news_required: bool = False
    comment: str = Field(default="forex-ai-trader", max_length=100)
    strategy: Strategy = "standard"
    training_symbol: str | None = Field(default=None, max_length=24)
    coordinator_bundle_id: str | None = Field(default=None, max_length=180)
    source_model_versions: dict[str, str] | None = None
    source_model_versions_hash: str | None = Field(
        default=None,
        pattern=r"^[a-f0-9]{64}$",
    )
    decision_key: str | None = Field(
        default=None,
        min_length=16,
        max_length=256,
        pattern=r"^[A-Za-z0-9_.:+-]+$",
    )
    feature_vector_hash: str | None = Field(
        default=None,
        pattern=r"^[a-f0-9]{64}$",
    )
    state_version: Literal["unified-market-v7"] | None = None
    feature_count: int | None = Field(default=None, ge=1, le=512)
    training_scope_contract: Literal["single-symbol-supervised-v1"] | None = None
    experience_use: Literal["explicit_tagged_experience_only"] | None = None

    @field_validator("symbol")
    @classmethod
    def normalize_symbol(cls, value: str) -> str:
        return value.strip().upper()

    @field_validator("training_symbol")
    @classmethod
    def normalize_training_symbol(cls, value: str | None) -> str | None:
        return value.strip().upper() if isinstance(value, str) else value


class OrderResponse(BaseModel):
    accepted: bool
    blocked: bool
    block_reasons: list[str] = Field(default_factory=list)
    mt5_response: dict[str, Any] | None = None
    execution_id: str | None = None
    idempotent_replay: bool = False
    reconciliation_status: Literal[
        "not_started",
        "confirmed",
        "recovered",
        "uncertain",
        "rejected",
    ] = "not_started"
    audit_lineage: dict[str, Any] | None = None


class ReconcileExecutionRequest(BaseModel):
    execution_id: str = Field(pattern=r"^exec_v1_[a-f0-9]{32}$")


class DemoSessionResetRequest(BaseModel):
    action: Literal["demo_session_reset"]


class PositionProtectionRequest(BaseModel):
    position_ticket: int = Field(ge=1)
    strategy: Literal[
        "fast_scalp",
        "rl_demo",
        "unified_candidate",
        "unified_learning_canary",
    ]
    stop_loss: float = Field(gt=0)
    policy_version: str = Field(min_length=1, max_length=100)
    reason: str = Field(min_length=1, max_length=200)


class DemoSmokeTestRequest(BaseModel):
    symbol: str = Field(min_length=3, max_length=20)
    count: int = Field(default=1, ge=1, le=3)
    hold_seconds: int = Field(default=5, ge=3, le=20)

    @field_validator("symbol")
    @classmethod
    def normalize_symbol(cls, value: str) -> str:
        return value.strip().upper()


class DemoSmokeCycle(BaseModel):
    cycle: int
    status: Literal["completed", "failed"]
    direction: Literal["buy", "sell"]
    comment: str
    position_ticket: int | None = None
    lot: float
    spread_points: float | None = None
    opened: bool = False
    verified: bool = False
    closed: bool = False
    realized_pnl: float | None = None
    error: str | None = None


class DemoSmokeTestResponse(BaseModel):
    success: bool
    blocked: bool = False
    block_reasons: list[str] = Field(default_factory=list)
    symbol: str
    broker_symbol: str | None = None
    requested_count: int
    completed_count: int
    hold_seconds: int
    stopped_early: bool
    smoke_magic: int
    total_realized_pnl: float
    cycles: list[DemoSmokeCycle] = Field(default_factory=list)


class RuntimeSettingsRequest(BaseModel):
    revision: int = Field(ge=0)
    values: dict[str, bool | int | float]


class Candle(BaseModel):
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    tick_volume: int
    spread: int | None = None
