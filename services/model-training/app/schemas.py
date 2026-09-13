from typing import Any, Literal

from math import isfinite

from pydantic import BaseModel, Field, model_validator


ModelType = Literal[
    "technical_direction_model",
    "news_reaction_model",
    "macro_bias_model",
    "market_regime_model",
    "entry_decision_model",
    "exit_decision_model",
    "risk_filter_model",
    "position_sizing_model",
    "unified_market_5m",
    "unified_market_15m",
    "unified_market_30m",
    "unified_impulse_5m",
    "unified_opportunity_5m",
]


class FastProfitAuxiliaryTargets(BaseModel):
    contract_version: Literal[
        "fast-profit-multitask-sequence-v1",
        "fast-profit-multitask-sequence-v2",
    ]
    # V2 adds a fully matured first-passage label for reaching +0.5R before
    # the stop. It is evaluation-only: the trainer must never synthesize it
    # from MFE or use it as an execution/promotion gate.
    fast_profit_bars_to_0p5r: list[int] | None = None
    fast_profit_bars_to_1r: list[int] = Field(min_length=1)
    fast_profit_direction: list[Literal[-1, 0, 1]] = Field(min_length=1)
    fast_profit_bars_to_1p5r: list[int] | None = None
    fast_profit_bars_to_2r: list[int] | None = None
    max_favorable_move_r: list[float] | None = None
    max_adverse_move_r: list[float] | None = None

    @model_validator(mode="after")
    def validate_versioned_half_r_target(self) -> "FastProfitAuxiliaryTargets":
        if self.contract_version == "fast-profit-multitask-sequence-v2":
            if self.fast_profit_bars_to_0p5r is None:
                raise ValueError("FAST_PROFIT_V2_HALF_R_TARGET_REQUIRED")
        elif self.fast_profit_bars_to_0p5r is not None:
            raise ValueError("FAST_PROFIT_V1_HALF_R_TARGET_FORBIDDEN")
        return self


class SelectionTrialLedger(BaseModel):
    """Complete, caller-recorded selection history for PBO/DSR.

    Rows in both matrices are candidates and columns are identical disjoint
    selection trials. Scores must be recorded before this training request;
    fold/seed replicas of one candidate are deliberately not accepted as
    multiple selection trials.
    """

    contract_version: Literal["selection-trial-ledger-v1"]
    candidate_ids: list[str] = Field(min_length=2, max_length=256)
    trial_ids: list[str] = Field(min_length=4, max_length=512)
    current_candidate_id: str = Field(min_length=1, max_length=200)
    selected_candidate_id: str = Field(min_length=1, max_length=200)
    in_sample_scores: list[list[float]] = Field(min_length=2)
    out_of_sample_scores: list[list[float]] = Field(min_length=2)
    candidate_sharpes: list[float] = Field(min_length=2)
    selected_candidate_returns: list[float] = Field(min_length=20)

    @model_validator(mode="after")
    def validate_complete_trial_ledger(self) -> "SelectionTrialLedger":
        candidates = [value.strip() for value in self.candidate_ids]
        trials = [value.strip() for value in self.trial_ids]
        if (
            any(not value for value in candidates)
            or len(set(candidates)) != len(candidates)
        ):
            raise ValueError("SELECTION_CANDIDATE_IDS_INVALID")
        if any(not value for value in trials) or len(set(trials)) != len(trials):
            raise ValueError("SELECTION_TRIAL_IDS_INVALID")
        if self.current_candidate_id != self.selected_candidate_id:
            raise ValueError("SELECTION_CURRENT_CANDIDATE_NOT_SELECTED")
        if self.selected_candidate_id not in candidates:
            raise ValueError("SELECTION_SELECTED_CANDIDATE_UNKNOWN")
        candidate_count = len(candidates)
        trial_count = len(trials)
        matrices = (self.in_sample_scores, self.out_of_sample_scores)
        if any(len(matrix) != candidate_count for matrix in matrices):
            raise ValueError("SELECTION_MATRIX_CANDIDATE_COUNT_MISMATCH")
        if any(
            len(row) != trial_count
            for matrix in matrices
            for row in matrix
        ):
            raise ValueError("SELECTION_MATRIX_TRIAL_COUNT_MISMATCH")
        numeric_groups = [
            *[row for matrix in matrices for row in matrix],
            self.candidate_sharpes,
            self.selected_candidate_returns,
        ]
        if len(self.candidate_sharpes) != candidate_count:
            raise ValueError("SELECTION_SHARPE_COUNT_MISMATCH")
        if any(not isfinite(float(value)) for group in numeric_groups for value in group):
            raise ValueError("SELECTION_TRIAL_LEDGER_NON_FINITE")
        return self


class TrainRequest(BaseModel):
    run_id: str
    bundle_id: str | None = Field(default=None, min_length=1, max_length=160)
    model_type: ModelType
    algorithm: Literal[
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
    ] = "logistic_regression"
    features: list[list[float]] = Field(min_length=1)
    labels: list[Literal[-1, 0, 1]] = Field(min_length=1)
    timestamps: list[str] | None = None
    symbols: list[str] | None = None
    # Primary Unified heads fit exactly one estimator per symbol and horizon.
    # This is optional only for non-Unified/legacy callers; the trainer's v7
    # contract requires it and rejects pooled rows fail-closed.
    training_symbol: str | None = Field(default=None, min_length=1, max_length=30)
    # Stable row lineage used when multiple observations from one completed
    # trade intentionally share a label-availability timestamp.
    observation_ids: list[str] | None = None
    # Episode lineage for path-dependent policies. Every state from one
    # position must remain in one temporal partition.
    group_ids: list[str] | None = None
    # Observation clock inside the episode. `timestamps` remains the later
    # label-availability/position-close clock used for temporal splitting.
    state_timestamps: list[str] | None = None
    # Optional row weights. Exit-policy callers use inverse episode length so
    # one long-lived position cannot dominate the classification objective.
    sample_weights: list[float] | None = None
    # Optional evaluation-only weights. This lets callers fit with a bounded
    # utility emphasis (for example faster profit arrival) while reporting
    # calibration/OOS quality on the non-utility population or on uniqueness
    # weights only. They never affect gradient fitting.
    evaluation_sample_weights: list[float] | None = None
    # Optional, fully matured five-M1-bar outcomes for the sequence-neural
    # research challengers.  A value of zero in a first-passage clock means
    # that the level was not reached within the observation window; values
    # 1..5 identify the first unambiguous hit.  These targets are never input
    # features and never grant execution authority.
    auxiliary_targets: FastProfitAuxiliaryTargets | None = None
    # Optional but mandatory for promotion. When absent, PBO and Deflated
    # Sharpe remain explicitly unavailable and the candidate fails closed.
    selection_trial_ledger: SelectionTrialLedger | None = None
    returns: list[float] | None = None
    returns_long: list[float] | None = None
    returns_short: list[float] | None = None
    transaction_costs: list[float] | None = None
    feature_names: list[str] | None = None
    # Sequence challengers receive the same compact chronological row payload
    # as tabular models. The trainer builds windows locally so N*T*F values are
    # never duplicated in JSON.
    sequence_length: int | None = Field(default=None, ge=2, le=4_096)
    sequence_cadence_seconds: int | None = Field(
        default=None,
        ge=1,
        le=86_400,
    )
    sequence_window_ids: list[str] | None = None
    sequence_available_times: list[str] | None = None
    # Semantic version of the feature/label contract.  Unified heads must
    # carry this so an artifact with identical names but different causal
    # semantics cannot be silently used for inference.
    state_version: str | None = Field(default=None, min_length=1, max_length=120)
    dataset_version: str | None = Field(default=None, min_length=1, max_length=240)
    dataset_manifest_id: str | None = Field(default=None, min_length=1, max_length=160)
    feature_set_version: str | None = Field(default=None, min_length=1, max_length=160)
    cost_model_version: str | None = Field(default=None, min_length=1, max_length=160)
    code_commit: str | None = Field(default=None, min_length=1, max_length=160)
    seed: int = Field(default=42, ge=0, le=2_147_483_647)
    label_contract: dict[str, Any] | None = None
    purge_gap_samples: int | None = Field(default=None, ge=0, le=100_000)
    purge_bars: int | None = Field(default=None, ge=0, le=10_000)
    validation_mode: Literal[
        "auto",
        "purged_walk_forward",
        "legacy_purged_split",
    ] = "auto"
    walk_forward_folds: int | None = Field(default=None, ge=1, le=10)
    walk_forward_window: Literal["expanding", "rolling"] = "expanding"
    rolling_train_bars: int | None = Field(default=None, ge=2, le=1_000_000)
    embargo_bars: int | None = Field(default=None, ge=1, le=10_000)
    locked_holdout_fraction: float | None = Field(default=None, gt=0, lt=0.5)
    # When omitted, three deterministic seeds derived from ``seed`` are used.
    # A caller can still request a one-seed diagnostic run, but the quality
    # gate will mark it NOT_READY when multi-seed evaluation is required.
    walk_forward_seeds: list[int] | None = Field(
        default=None,
        min_length=1,
        max_length=8,
    )
    # Operationally split expensive walk-forward evaluation into durable
    # requests.  Each request fits at most this many fold/seed estimators and
    # atomically checkpoints evaluation-only evidence.  The final deployable
    # artifact is still produced only after every fold/seed and the locked
    # final fit have completed; partial estimators are never artifacts.
    walk_forward_chunk_size: int | None = Field(
        default=None,
        ge=1,
        le=8,
    )
    # Caller-owned optimistic cursor. Retrying the same HTTP request with the
    # same cursor replays the durable checkpoint instead of consuming another
    # fold/seed unit while the Worker still owns one heavy-queue turn.
    walk_forward_chunk_index: int | None = Field(
        default=None,
        ge=0,
        le=80,
    )
    transaction_cost_bps: float = Field(default=1.0, ge=0, le=1_000)

    @model_validator(mode="after")
    def validate_walk_forward_chunk_cursor(self) -> "TrainRequest":
        if (self.walk_forward_chunk_size is None) != (
            self.walk_forward_chunk_index is None
        ):
            raise ValueError("WALK_FORWARD_CHUNK_CONFIG_INCOMPLETE")
        return self


class TrainResult(BaseModel):
    run_id: str
    model_version: str
    status: Literal["trained", "rejected", "partial"]
    metrics: dict[str, float]
    artifact_path: str | None = None
    algorithm: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class NewsLanguageTrainRequest(BaseModel):
    max_samples: int = Field(default=10_000, ge=200, le=100_000)
    minimum_samples: int = Field(default=300, ge=100, le=100_000)
    minimum_trusted_samples: int = Field(default=200, ge=100, le=100_000)
    validation_fraction: float = Field(default=0.15, ge=0.10, le=0.20)
    test_fraction: float = Field(default=0.15, ge=0.10, le=0.20)
    max_features: int = Field(default=40_000, ge=2_000, le=200_000)
    seed: int = Field(default=42, ge=0, le=2_147_483_647)
    force: bool = False


class NewsLanguageTrainResult(BaseModel):
    run_id: str
    model_version: str | None = None
    status: Literal["trained", "rejected", "skipped", "failed"]
    detail: str
    samples: int = 0
    train_samples: int = 0
    validation_samples: int = 0
    test_samples: int = 0
    metrics: dict[str, float] = Field(default_factory=dict)
    artifact_path: str | None = None
    dataset_fingerprint: str | None = None
    research_only: bool = True
    execution_allowed: bool = False


class NewsLanguagePredictRequest(BaseModel):
    title: str = Field(min_length=1, max_length=500)
    body: str = Field(default="", max_length=30_000)
    source: str = Field(default="UNKNOWN", max_length=200)


class NewsNumericClaim(BaseModel):
    role: Literal[
        "actual",
        "forecast",
        "previous",
        "revised",
        "change",
        "target",
        "other",
    ]
    raw_value: str
    value: float
    unit: Literal[
        "percent",
        "basis_points",
        "index",
        "currency",
        "count",
        "rate",
        "unknown",
    ] = "unknown"
    direction: Literal["up", "down", "unchanged", "unknown"] = "unknown"
    comparison: Literal[
        "above_forecast",
        "below_forecast",
        "in_line",
        "not_applicable",
        "unknown",
    ] = "unknown"


class NewsLanguagePrediction(BaseModel):
    schema_version: str = "news-language-structured-v2"
    model_version: str
    event_type: str
    event_family: str
    impact_level: Literal["low", "medium", "high"]
    currency: str | None = None
    currencies: list[str] = Field(default_factory=list)
    countries: list[str] = Field(default_factory=list)
    central_banks: list[str] = Field(default_factory=list)
    tone: str
    stance: Literal["hawkish", "dovish", "mixed", "neutral", "unknown"]
    risk_sentiment: Literal["risk_on", "risk_off", "neutral", "unknown"]
    event_phase: Literal[
        "scheduled",
        "pre_release",
        "released",
        "revised",
        "commentary",
        "unknown",
    ]
    time_horizon: Literal[
        "immediate",
        "intraday",
        "multiday",
        "structural",
        "unknown",
    ]
    numeric_claims: list[NewsNumericClaim] = Field(default_factory=list)
    uncertainty_flags: list[str] = Field(default_factory=list)
    quality_flags: list[str] = Field(default_factory=list)
    affected_symbols: list[str] = Field(default_factory=list)
    task_confidences: dict[str, float] = Field(default_factory=dict)
    structured_confidence: float = Field(ge=0, le=1)
    confidence: float = Field(ge=0, le=1)
    abstained: bool
    title_fa: str
    summary_fa: str
    market_impact_fa: str
    research_only: bool = True
    execution_allowed: bool = False
