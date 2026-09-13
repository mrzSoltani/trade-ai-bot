from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class PredictionRequest(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    model_version: str = Field(min_length=1, max_length=200)
    features: list[float] | None = Field(default=None, min_length=1, max_length=1000)
    sequence_features: list[list[float]] | None = Field(
        default=None,
        min_length=2,
        max_length=4_096,
    )
    sequence_timestamps: list[str] | None = Field(
        default=None,
        min_length=2,
        max_length=4_096,
    )
    sequence_available_times: list[str] | None = Field(
        default=None,
        min_length=2,
        max_length=4_096,
    )
    sequence_window_ids: list[str] | None = Field(
        default=None,
        min_length=2,
        max_length=4_096,
    )
    timestamp: str | None = None
    model_type: str | None = Field(default=None, min_length=1, max_length=100)
    feature_names: list[str] | None = Field(default=None, min_length=1, max_length=1000)
    symbol: str | None = Field(default=None, min_length=1, max_length=30)
    timeframe: str | None = Field(default=None, min_length=1, max_length=30)
    feature_set_version: str | None = Field(
        default=None,
        min_length=1,
        max_length=200,
    )
    state_version: str | None = Field(
        default=None,
        min_length=1,
        max_length=200,
    )


class PredictionResponse(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    model_version: str
    prediction: Any
    confidence: float
    probabilities: dict[str, float]
    timestamp: str
    features_used: int
    model_type: str | None = None
    algorithm: str | None = None
    feature_names: list[str] | None = None
    decision_threshold: float = 0.0
    abstained: bool = False
    abstention_reasons: list[str] = Field(default_factory=list)
    normalized_entropy: float = Field(ge=0, le=1)
    probability_margin: float = Field(ge=0, le=1)
    ensemble_disagreement: float | None = Field(default=None, ge=0, le=1)
    ood_score: float | None = Field(default=None, ge=0)
    out_of_distribution: bool | None = None
    calibration: dict[str, Any] = Field(default_factory=dict)
    lineage: dict[str, Any] = Field(default_factory=dict)
    # Optional research-only outputs from a shared neural encoder. These are
    # descriptive Shadow forecasts (for example five-bar time-to-profit CDF),
    # never an order or execution instruction.
    auxiliary: dict[str, Any] | None = None
