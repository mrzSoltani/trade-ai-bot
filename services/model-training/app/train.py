from __future__ import annotations

import gc
import json
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from math import ceil, exp, isfinite, log, sqrt
from pathlib import Path
from statistics import NormalDist
from typing import Any
from uuid import uuid4

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .artifact_types import DirectionalHurdleClassifier, RobustSoftVotingClassifier
from .causal_ssm_classifier import CausalStateSpaceClassifier
from .config import Settings, settings as service_settings
from .neural_classifier import TabMClassifier
from .patchtst_classifier import PatchTSTLiteClassifier
from .schemas import SelectionTrialLedger, TrainRequest, TrainResult
from .sequence_classifier import TemporalConvClassifier
from .temporal_research import (
    net_profit_objective,
    oos_feature_association,
    temporal_feature_reasoning,
)
from .unified_contract import (
    UNIFIED_PER_SYMBOL_ARTIFACT_SCHEMA_VERSION,
    UNIFIED_PER_SYMBOL_CONTRACT_VERSION,
    is_primary_unified_model,
    is_symbol_scoped_unified_model,
    normalize_unified_training_symbol,
    validate_symbol_aware_training_contract,
)
from .walk_forward import IndexWindow, WalkForwardPlan, build_walk_forward_plan

SEQUENCE_ALGORITHMS = frozenset({"temporal_cnn", "patchtst", "causal_ssm"})
RESEARCH_EVENT_MODEL_TYPES = frozenset(
    {"unified_impulse_5m", "unified_opportunity_5m"}
)
EXIT_POLICY_MODEL_TYPES = frozenset({"exit_decision_model"})
RESEARCH_ONLY_MODEL_TYPES = RESEARCH_EVENT_MODEL_TYPES | EXIT_POLICY_MODEL_TYPES
PROMOTION_GATED_MODEL_TYPES = frozenset(
    {
        "technical_direction_model",
        "news_reaction_model",
        "macro_bias_model",
        "market_regime_model",
        "entry_decision_model",
        "risk_filter_model",
        "position_sizing_model",
        "unified_market_5m",
        "unified_market_15m",
        "unified_market_30m",
    }
)
SIGNED_DIRECTION_THRESHOLD_CONTRACT = (
    "signed_direction_vs_flat_margin_calibration_v1"
)


@dataclass(frozen=True)
class Dataset:
    features: np.ndarray
    labels: np.ndarray
    encoded_labels: np.ndarray
    label_classes: np.ndarray
    timestamps: list[str] | None
    symbols: list[str] | None
    returns: np.ndarray | None
    transaction_costs: np.ndarray | None
    feature_names: list[str]
    returns_long: np.ndarray | None = None
    returns_short: np.ndarray | None = None
    holding_period_minutes: int | None = None
    sequence_window_ids: list[str] | None = None
    sequence_available_times: list[str] | None = None
    input_contract: dict[str, Any] | None = None
    group_ids: list[str] | None = None
    state_timestamps: list[str] | None = None
    sample_weights: np.ndarray | None = None
    evaluation_sample_weights: np.ndarray | None = None
    auxiliary_targets: dict[str, np.ndarray] | None = None
    fast_profit_auxiliary_contract_version: str | None = None
    training_symbol: str | None = None


@dataclass(frozen=True)
class PurgedSplit:
    train: slice
    validation: slice
    test: slice
    purge_gap_samples: int


@dataclass(frozen=True)
class EvaluationTrace:
    """Predictions for one immutable chronological evaluation slice."""

    sample_indices: np.ndarray
    predicted_encoded: np.ndarray
    probabilities: np.ndarray
    model_classes: np.ndarray


WALK_FORWARD_CHUNK_CONTRACT = "walk-forward-fold-seed-checkpoint-v1"


@dataclass(frozen=True)
class WalkForwardChunkPending:
    """A durable evaluation boundary, never a partially trained model."""

    completed_evaluations: int
    total_evaluations: int
    next_stage: str
    dataset_fingerprint: str
    configuration_fingerprint: str
    split_fingerprint: str

    @property
    def percent(self) -> float:
        return round(
            self.completed_evaluations / max(1, self.total_evaluations) * 100,
            2,
        )


def _digest_numpy_array(digest: Any, value: np.ndarray | None) -> None:
    if value is None:
        digest.update(b"<none>")
        return
    contiguous = np.ascontiguousarray(value)
    digest.update(str(contiguous.dtype).encode("ascii"))
    digest.update(json.dumps(contiguous.shape).encode("ascii"))
    digest.update(contiguous.tobytes())


def _digest_optional_strings(
    digest: Any,
    values: list[str] | None,
) -> None:
    if values is None:
        digest.update(b"<none>")
        return
    for value in values:
        encoded = value.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)


def _walk_forward_dataset_fingerprint(dataset: Dataset) -> str:
    digest = sha256(WALK_FORWARD_CHUNK_CONTRACT.encode("ascii"))
    for value in (
        dataset.features,
        dataset.labels,
        dataset.encoded_labels,
        dataset.label_classes,
        dataset.returns,
        dataset.transaction_costs,
        dataset.returns_long,
        dataset.returns_short,
        dataset.sample_weights,
        dataset.evaluation_sample_weights,
    ):
        _digest_numpy_array(digest, value)
    for values in (
        dataset.timestamps,
        dataset.symbols,
        dataset.sequence_window_ids,
        dataset.sequence_available_times,
        dataset.group_ids,
        dataset.state_timestamps,
        dataset.feature_names,
    ):
        _digest_optional_strings(digest, values)
    if dataset.auxiliary_targets is None:
        digest.update(b"<no-auxiliary-targets>")
    else:
        for name in sorted(dataset.auxiliary_targets):
            digest.update(name.encode("utf-8"))
            _digest_numpy_array(digest, dataset.auxiliary_targets[name])
    digest.update(json.dumps(
        {
            "holding_period_minutes": dataset.holding_period_minutes,
            "input_contract": dataset.input_contract,
            "fast_profit_auxiliary_contract_version": (
                dataset.fast_profit_auxiliary_contract_version
            ),
            "training_symbol": dataset.training_symbol,
        },
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8"))
    return digest.hexdigest()


def _walk_forward_configuration_fingerprint(
    request: TrainRequest,
    settings: Settings,
) -> str:
    excluded_payload_fields = {
        "features",
        "labels",
        "timestamps",
        "symbols",
        "group_ids",
        "state_timestamps",
        "sample_weights",
        "evaluation_sample_weights",
        "auxiliary_targets",
        "returns",
        "returns_long",
        "returns_short",
        "transaction_costs",
        "sequence_window_ids",
        "sequence_available_times",
        # Chunk size changes the amount of work per request, never the model,
        # split, evidence, gate, or artifact identity.
        "walk_forward_chunk_size",
        "walk_forward_chunk_index",
    }
    request_control = request.model_dump(
        mode="json",
        exclude=excluded_payload_fields,
    )
    settings_values = settings.model_dump(mode="json")
    model_settings = {
        key: value
        for key, value in settings_values.items()
        if key.startswith("model_")
        or key in {"scientific_cpu_threads", "torch_num_interop_threads"}
    }
    return sha256(json.dumps(
        {
            "contract": WALK_FORWARD_CHUNK_CONTRACT,
            "request": request_control,
            "model_settings": model_settings,
        },
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")).hexdigest()


def _walk_forward_split_fingerprint(
    plan: WalkForwardPlan,
    seeds: list[int],
) -> str:
    window = lambda value: [value.start, value.stop]
    payload = {
        "contract": WALK_FORWARD_CHUNK_CONTRACT,
        "window_mode": plan.window_mode,
        "timestamp_group_count": plan.timestamp_group_count,
        "purge_groups": plan.purge_groups,
        "embargo_groups": plan.embargo_groups,
        "development": window(plan.development),
        "final_training": window(plan.final_training),
        "locked_holdout": window(plan.locked_holdout),
        "folds": [
            {
                "index": fold.index,
                "train": window(fold.train),
                "purge": window(fold.purge),
                "calibration": window(fold.calibration),
                "embargo": window(fold.embargo),
                "validation": window(fold.validation),
            }
            for fold in plan.folds
        ],
        "seeds": seeds,
    }
    return sha256(json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")).hexdigest()


def _walk_forward_chunk_checkpoint_path(
    request: TrainRequest,
    settings: Settings,
) -> Path:
    directory = settings.artifacts_path / ".training-checkpoints"
    name = sha256(request.run_id.encode("utf-8")).hexdigest()
    return directory / f"{name}.joblib"


def _remove_walk_forward_chunk_checkpoint(
    request: TrainRequest,
    settings: Settings,
) -> None:
    if request.walk_forward_chunk_size is None:
        return
    try:
        _walk_forward_chunk_checkpoint_path(request, settings).unlink(
            missing_ok=True,
        )
    except OSError:
        # A stale completed checkpoint cannot override the completed-result
        # cache/registry and is safer than turning a durable final artifact
        # into an HTTP failure solely because antivirus held the file briefly.
        pass


def _valid_walk_forward_chunk_state(
    value: Any,
    *,
    request: TrainRequest,
    dataset: Dataset,
    plan: WalkForwardPlan,
    seeds: list[int],
    dataset_fingerprint: str,
    configuration_fingerprint: str,
    split_fingerprint: str,
) -> bool:
    if not isinstance(value, dict):
        return False
    ordered_units = [
        (fold.index, seed)
        for fold in plan.folds
        for seed in seeds
    ]
    completed = value.get("completed_evaluations")
    records = value.get("records")
    thresholds = value.get("thresholds")
    temporal_records = value.get("temporal_reasoning_records")
    importance_records = value.get("feature_importance_records")
    traces_by_seed = value.get("oos_traces_by_seed")
    if (
        value.get("schema_version") != WALK_FORWARD_CHUNK_CONTRACT
        or value.get("run_id") != request.run_id
        or value.get("algorithm") != request.algorithm
        or value.get("model_type") != request.model_type
        or value.get("training_symbol") != dataset.training_symbol
        or value.get("dataset_fingerprint") != dataset_fingerprint
        or value.get("configuration_fingerprint")
        != configuration_fingerprint
        or value.get("split_fingerprint") != split_fingerprint
        or value.get("seeds") != seeds
        or not isinstance(completed, int)
        or completed < 0
        or completed > len(ordered_units)
        or not isinstance(records, list)
        or len(records) != completed
        or not isinstance(thresholds, list)
        or len(thresholds) != completed
        or not isinstance(temporal_records, list)
        or len(temporal_records) != completed
        or not isinstance(importance_records, list)
        or not isinstance(traces_by_seed, dict)
    ):
        return False
    expected_units = ordered_units[:completed]
    for record, temporal, expected in zip(
        records,
        temporal_records,
        expected_units,
        strict=True,
    ):
        if (
            not isinstance(record, dict)
            or (record.get("fold"), record.get("seed")) != expected
            or not isinstance(temporal, dict)
            or (temporal.get("fold"), temporal.get("seed")) != expected
        ):
            return False
    expected_counts = {
        seed: sum(unit_seed == seed for _, unit_seed in expected_units)
        for seed in seeds
    }
    for seed in seeds:
        traces = traces_by_seed.get(seed)
        if not isinstance(traces, list) or len(traces) != expected_counts[seed]:
            return False
        for trace in traces:
            if not isinstance(trace, EvaluationTrace):
                return False
            indices = np.asarray(trace.sample_indices)
            predictions = np.asarray(trace.predicted_encoded)
            probabilities = np.asarray(trace.probabilities)
            if (
                indices.ndim != 1
                or predictions.ndim != 1
                or len(indices) != len(predictions)
                or probabilities.ndim != 2
                or len(probabilities) != len(indices)
                or np.any(indices < 0)
                or np.any(indices >= len(dataset.features))
            ):
                return False
    completed_set = set(expected_units)
    if any(
        not isinstance(record, dict)
        or (record.get("fold"), record.get("seed")) not in completed_set
        for record in importance_records
    ):
        return False
    return True


def _load_walk_forward_chunk_checkpoint(
    request: TrainRequest,
    dataset: Dataset,
    settings: Settings,
    plan: WalkForwardPlan,
    seeds: list[int],
    *,
    dataset_fingerprint: str,
    configuration_fingerprint: str,
    split_fingerprint: str,
) -> dict[str, Any] | None:
    path = _walk_forward_chunk_checkpoint_path(request, settings)
    try:
        value = joblib.load(path)
    except FileNotFoundError:
        return None
    except Exception:
        # A truncated/crashed write or unreadable local checkpoint must never
        # be combined with a new fit. Reset it and rebuild from unit zero.
        path.unlink(missing_ok=True)
        return None
    if not _valid_walk_forward_chunk_state(
        value,
        request=request,
        dataset=dataset,
        plan=plan,
        seeds=seeds,
        dataset_fingerprint=dataset_fingerprint,
        configuration_fingerprint=configuration_fingerprint,
        split_fingerprint=split_fingerprint,
    ):
        path.unlink(missing_ok=True)
        return None
    return value


def _write_walk_forward_chunk_checkpoint(
    request: TrainRequest,
    settings: Settings,
    state: dict[str, Any],
) -> None:
    path = _walk_forward_chunk_checkpoint_path(request, settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{uuid4().hex}.tmp")
    try:
        joblib.dump(state, temporary, compress=3)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _walk_forward_chunk_cursor_disposition(
    requested_index: int,
    completed_evaluations: int,
) -> str:
    """Replay lost responses; fail closed when caller evidence is ahead."""

    if requested_index > completed_evaluations:
        raise ValueError("WALK_FORWARD_CHUNK_INDEX_AHEAD_OF_CHECKPOINT")
    return (
        "replay"
        if requested_index < completed_evaluations
        else "advance"
    )


def _logistic_model(seed: int = 42) -> Pipeline:
    return Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=2_000,
                    class_weight="balanced",
                    random_state=seed,
                ),
            ),
        ]
    )


def _random_forest_model(seed: int = 42) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=400,
        min_samples_leaf=8,
        max_features="sqrt",
        class_weight="balanced_subsample",
        # Fold/seed models are trained sequentially; a single worker keeps
        # peak RAM predictable on the always-on trading host.
        n_jobs=1,
        random_state=seed,
    )


def _xgboost_model(class_count: int, seed: int = 42):
    from xgboost import XGBClassifier

    multiclass = class_count > 2
    return XGBClassifier(
        n_estimators=350,
        max_depth=4,
        learning_rate=0.03,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_weight=4,
        reg_alpha=0.05,
        reg_lambda=1.5,
        objective="multi:softprob" if multiclass else "binary:logistic",
        num_class=class_count if multiclass else None,
        eval_metric="mlogloss" if multiclass else "logloss",
        n_jobs=1,
        random_state=seed,
    )


def _lightgbm_model(class_count: int, seed: int = 42):
    from lightgbm import LGBMClassifier

    multiclass = class_count > 2
    return LGBMClassifier(
        n_estimators=350,
        max_depth=5,
        num_leaves=24,
        learning_rate=0.03,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.05,
        reg_lambda=1.5,
        objective="multiclass" if multiclass else "binary",
        num_class=class_count if multiclass else None,
        class_weight="balanced",
        n_jobs=1,
        random_state=seed,
        verbosity=-1,
    )


def _tabm_model(
    seed: int = 42,
    configuration: Settings | None = None,
) -> TabMClassifier:
    """Build the opt-in neural challenger without importing torch eagerly."""
    configuration = configuration or service_settings
    return TabMClassifier(
        epochs=configuration.model_tabm_epochs,
        batch_size=configuration.model_tabm_batch_size,
        learning_rate=configuration.model_tabm_learning_rate,
        weight_decay=configuration.model_tabm_weight_decay,
        ensemble_size=configuration.model_tabm_ensemble_size,
        n_blocks=configuration.model_tabm_n_blocks,
        d_block=configuration.model_tabm_d_block,
        dropout=configuration.model_tabm_dropout,
        class_weight=configuration.model_tabm_class_weight,
        device=configuration.model_tabm_device,
        num_threads=configuration.model_tabm_num_threads,
        seed=seed,
    )


def _temporal_cnn_model(
    seed: int,
    configuration: Settings,
    input_contract: dict[str, Any] | None,
) -> TemporalConvClassifier:
    if not input_contract or input_contract.get("kind") != "causal_sequence":
        raise ValueError("TEMPORAL_CNN_INPUT_CONTRACT_REQUIRED")
    return TemporalConvClassifier(
        sequence_length=int(input_contract["sequence_length"]),
        feature_count=int(input_contract["base_feature_count"]),
        hidden_channels=configuration.model_tcn_hidden_channels,
        levels=configuration.model_tcn_levels,
        kernel_size=configuration.model_tcn_kernel_size,
        dropout=configuration.model_tcn_dropout,
        epochs=configuration.model_tcn_epochs,
        batch_size=configuration.model_tcn_batch_size,
        learning_rate=configuration.model_tcn_learning_rate,
        weight_decay=configuration.model_tcn_weight_decay,
        class_weight=configuration.model_tcn_class_weight,
        pretrain_epochs=configuration.model_sequence_pretrain_epochs,
        pretrain_mask_ratio=configuration.model_sequence_pretrain_mask_ratio,
        auxiliary_loss_weight=configuration.model_sequence_auxiliary_loss_weight,
        device=configuration.model_tcn_device,
        num_threads=configuration.model_tcn_num_threads,
        seed=seed,
    )


def _patchtst_model(
    seed: int,
    configuration: Settings,
    input_contract: dict[str, Any] | None,
) -> PatchTSTLiteClassifier:
    if not input_contract or input_contract.get("kind") != "causal_sequence":
        raise ValueError("PATCHTST_INPUT_CONTRACT_REQUIRED")
    return PatchTSTLiteClassifier(
        sequence_length=int(input_contract["sequence_length"]),
        feature_count=int(input_contract["base_feature_count"]),
        patch_length=configuration.model_patchtst_patch_length,
        patch_stride=configuration.model_patchtst_patch_stride,
        d_model=configuration.model_patchtst_d_model,
        n_heads=configuration.model_patchtst_n_heads,
        encoder_layers=configuration.model_patchtst_encoder_layers,
        feedforward_multiplier=configuration.model_patchtst_feedforward_multiplier,
        dropout=configuration.model_patchtst_dropout,
        epochs=configuration.model_patchtst_epochs,
        batch_size=configuration.model_patchtst_batch_size,
        learning_rate=configuration.model_patchtst_learning_rate,
        weight_decay=configuration.model_patchtst_weight_decay,
        class_weight=configuration.model_patchtst_class_weight,
        pretrain_epochs=configuration.model_sequence_pretrain_epochs,
        pretrain_mask_ratio=configuration.model_sequence_pretrain_mask_ratio,
        auxiliary_loss_weight=configuration.model_sequence_auxiliary_loss_weight,
        device=configuration.model_patchtst_device,
        num_threads=configuration.model_patchtst_num_threads,
        seed=seed,
    )


def _causal_ssm_model(
    seed: int,
    configuration: Settings,
    input_contract: dict[str, Any] | None,
) -> CausalStateSpaceClassifier:
    if not input_contract or input_contract.get("kind") != "causal_sequence":
        raise ValueError("CAUSAL_SSM_INPUT_CONTRACT_REQUIRED")
    return CausalStateSpaceClassifier(
        sequence_length=int(input_contract["sequence_length"]),
        feature_count=int(input_contract["base_feature_count"]),
        d_model=configuration.model_ssm_d_model,
        d_state=configuration.model_ssm_d_state,
        layers=configuration.model_ssm_layers,
        feedforward_multiplier=configuration.model_ssm_feedforward_multiplier,
        dropout=configuration.model_ssm_dropout,
        epochs=configuration.model_ssm_epochs,
        batch_size=configuration.model_ssm_batch_size,
        learning_rate=configuration.model_ssm_learning_rate,
        weight_decay=configuration.model_ssm_weight_decay,
        class_weight=configuration.model_ssm_class_weight,
        pretrain_epochs=configuration.model_sequence_pretrain_epochs,
        pretrain_mask_ratio=configuration.model_sequence_pretrain_mask_ratio,
        auxiliary_loss_weight=configuration.model_sequence_auxiliary_loss_weight,
        device=configuration.model_ssm_device,
        num_threads=configuration.model_ssm_num_threads,
        seed=seed,
    )


def build_model(
    name: str,
    class_count: int,
    seed: int = 42,
    configuration: Settings | None = None,
    input_contract: dict[str, Any] | None = None,
):
    configuration = configuration or service_settings
    if name == "logistic_regression":
        return _logistic_model(seed)
    if name == "random_forest":
        return _random_forest_model(seed)
    if name == "xgboost":
        return _xgboost_model(class_count, seed)
    if name == "lightgbm":
        return _lightgbm_model(class_count, seed)
    if name == "lightgbm_hurdle":
        if class_count != 3:
            raise ValueError("DIRECTIONAL_HURDLE_REQUIRES_THREE_CLASSES")
        return DirectionalHurdleClassifier(
            activity_estimator=_lightgbm_model(2, seed),
            direction_estimator=_lightgbm_model(2, seed + 10_007),
            # Dataset labels are ordinal-encoded from [-1, 0, 1], therefore
            # encoded class 1 is the no-trade/flat state.
            flat_class=1,
        )
    if name == "tabm":
        return _tabm_model(seed, configuration)
    if name == "temporal_cnn":
        return _temporal_cnn_model(seed, configuration, input_contract)
    if name == "patchtst":
        return _patchtst_model(seed, configuration, input_contract)
    if name == "causal_ssm":
        return _causal_ssm_model(seed, configuration, input_contract)
    if name == "ensemble":
        estimators: list[tuple[str, Any]] = [
            ("logistic", _logistic_model(seed)),
            ("random_forest", _random_forest_model(seed)),
        ]
        # The service can still train a strong, deterministic soft-voting model
        # when an optional gradient-boosting wheel is unavailable.
        try:
            estimators.append(("lightgbm", _lightgbm_model(class_count, seed)))
        except (ImportError, OSError):
            pass
        try:
            estimators.append(("xgboost", _xgboost_model(class_count, seed)))
        except (ImportError, OSError):
            pass
        return RobustSoftVotingClassifier(estimators=estimators)
    raise ValueError("UNSUPPORTED_ALGORITHM")


def _fit_model(
    model: Any,
    features: np.ndarray,
    labels: np.ndarray,
    sample_weights: np.ndarray | None = None,
    auxiliary_targets: dict[str, np.ndarray] | None = None,
) -> Any:
    """Fit without silently discarding position-balanced exit weights."""

    # The v2 half-R first-passage clock is a research evaluation target only.
    # Keeping it outside the estimator contract prevents accidental gradient
    # use and makes "missing" distinguishable from an inferred MFE proxy.
    fit_auxiliary_targets = (
        {
            name: values
            for name, values in auxiliary_targets.items()
            if name != "fast_profit_bars_to_0p5r"
        }
        if auxiliary_targets is not None
        else None
    )

    if fit_auxiliary_targets is not None and not isinstance(
        model,
        (TemporalConvClassifier, PatchTSTLiteClassifier),
    ):
        raise ValueError("FAST_PROFIT_AUXILIARY_UNSUPPORTED_ALGORITHM")
    if isinstance(model, (TemporalConvClassifier, PatchTSTLiteClassifier)):
        return model.fit(
            features,
            labels,
            sample_weight=sample_weights,
            auxiliary_targets=fit_auxiliary_targets,
        )
    if sample_weights is None:
        return model.fit(features, labels)
    if len(sample_weights) != len(features):
        raise ValueError("SAMPLE_WEIGHT_LENGTH_MISMATCH")
    if isinstance(model, Pipeline):
        return model.fit(
            features,
            labels,
            classifier__sample_weight=sample_weights,
        )
    if isinstance(model, RobustSoftVotingClassifier):
        return model.fit(features, labels, sample_weight=sample_weights)
    if isinstance(model, DirectionalHurdleClassifier):
        return model.fit(features, labels, sample_weight=sample_weights)
    if isinstance(model, TabMClassifier):
        return model.fit(features, labels, sample_weight=sample_weights)
    if model.__class__.__module__.startswith(("lightgbm", "xgboost", "sklearn")):
        return model.fit(features, labels, sample_weight=sample_weights)
    raise ValueError("SAMPLE_WEIGHT_UNSUPPORTED_ALGORITHM")


def _normalized_feature_importance(
    model: Any,
    feature_count: int,
) -> np.ndarray | None:
    """Return bounded relative importance without changing model decisions.

    LightGBM gain is preferred over split count. Other tabular estimators use
    their native importance or absolute coefficient. This is observability
    evidence only: it is never fed back into the same fit and is not a causal
    interpretation of a correlated feature matrix.
    """

    estimator = model
    if isinstance(model, Pipeline):
        estimator = model.named_steps.get("classifier", model)
    # The two-stage hurdle is the primary Unified classifier.  Its wrapper
    # intentionally exposes probabilities rather than pretending to be one
    # booster, so combine the fitted activity and direction estimators here.
    # This is report-only evidence and never changes either stage's weights.
    if isinstance(estimator, DirectionalHurdleClassifier):
        component_vectors = [
            vector
            for component in (
                getattr(estimator, "activity_estimator_", None),
                getattr(estimator, "direction_estimator_", None),
            )
            if component is not None
            for vector in [_normalized_feature_importance(component, feature_count)]
            if vector is not None
        ]
        if not component_vectors:
            return None
        combined = np.mean(np.vstack(component_vectors), axis=0)
        total = float(np.sum(combined))
        return combined / total if isfinite(total) and total > 0 else None
    values: Any = None
    booster = getattr(estimator, "booster_", None)
    if booster is not None and hasattr(booster, "feature_importance"):
        values = booster.feature_importance(importance_type="gain")
    elif hasattr(estimator, "feature_importances_"):
        values = getattr(estimator, "feature_importances_")
    elif hasattr(estimator, "coef_"):
        coefficients = np.asarray(getattr(estimator, "coef_"), dtype=np.float64)
        values = (
            np.mean(np.abs(coefficients), axis=0)
            if coefficients.ndim == 2
            else np.abs(coefficients)
        )
    if values is None:
        return None
    vector = np.asarray(values, dtype=np.float64).reshape(-1)
    if len(vector) != feature_count or not np.isfinite(vector).all():
        return None
    vector = np.maximum(0.0, vector)
    total = float(np.sum(vector))
    if not isfinite(total) or total <= 0:
        return None
    return vector / total


def _feature_selection_stability(
    records: list[dict[str, Any]],
    feature_names: list[str],
    maximum_features: int = 50,
) -> dict[str, Any]:
    """Summarize repeatability across temporal folds and random seeds.

    A feature must repeatedly receive gain in independent training windows to
    rank highly. The summary deliberately does not mutate execution weights;
    promotion still depends on OOS/locked-holdout gates.
    """

    usable = [
        record
        for record in records
        if isinstance(record.get("importance"), np.ndarray)
        and len(record["importance"]) == len(feature_names)
    ]
    if not usable:
        return {
            "available": False,
            "reason": "ESTIMATOR_FEATURE_IMPORTANCE_UNAVAILABLE",
            "semantics": "training_fold_selection_stability_not_causal",
        }
    matrix = np.vstack([record["importance"] for record in usable])
    median = np.median(matrix, axis=0)
    mean = np.mean(matrix, axis=0)
    lower = np.quantile(matrix, 0.25, axis=0)
    upper = np.quantile(matrix, 0.75, axis=0)
    selection_frequency = np.mean(matrix > 0, axis=0)
    ranks = np.argsort(np.argsort(-matrix, axis=1), axis=1)
    rank_denominator = max(1, len(feature_names) - 1)
    median_rank_percentile = np.median(
        1.0 - (ranks / rank_denominator),
        axis=0,
    )
    # Median evidence is discounted when selection is seed/fold-specific or
    # its interquartile range is unstable. This is a reporting rank only.
    robust_score = (
        median
        * selection_frequency
        * median_rank_percentile
        / (1.0 + np.maximum(0.0, upper - lower))
    )
    order = np.argsort(-robust_score)[: max(1, maximum_features)]
    features = [
        {
            "name": feature_names[int(index)],
            "robust_score": float(robust_score[index]),
            "median_normalized_gain": float(median[index]),
            "mean_normalized_gain": float(mean[index]),
            "interquartile_range": float(upper[index] - lower[index]),
            "selection_frequency": float(selection_frequency[index]),
            "median_rank_percentile": float(median_rank_percentile[index]),
        }
        for index in order
    ]
    return {
        "available": True,
        "semantics": "training_fold_selection_stability_not_causal",
        "weight_application": "none_report_only",
        "importance_kind": "normalized_gain_or_native_absolute_importance",
        "record_count": len(usable),
        "independent_fold_count": len(
            {int(record["fold"]) for record in usable}
        ),
        "seed_count": len({int(record["seed"]) for record in usable}),
        "feature_count": len(feature_names),
        "reported_feature_count": len(features),
        "features": features,
        "warning": (
            "stable association is not causality; correlated features may "
            "share or exchange gain"
        ),
    }


def _feature_stability_evidence_records(
    native_records: list[dict[str, Any]],
    temporal_records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], str]:
    """Use native importance when available, otherwise absolute OOS association.

    Neural challengers do not all expose a trustworthy native gain vector.
    Their frozen-fold OOS outcome associations are still comparable across
    folds/seeds and can establish *stability*, without claiming causality or
    feeding the outcome back into the fit.  This prevents a missing estimator
    API from becoming a permanent promotion blocker while keeping the locked
    holdout untouched.
    """

    if native_records:
        return native_records, "native_gain_or_absolute_coefficient"
    fallback: list[dict[str, Any]] = []
    for record in temporal_records:
        association = record.get("association")
        if not isinstance(association, np.ndarray):
            continue
        values = np.abs(np.asarray(association, dtype=np.float64).reshape(-1))
        total = float(np.sum(values))
        if not np.isfinite(values).all() or not isfinite(total) or total <= 0:
            continue
        fallback.append({
            "fold": int(record.get("fold", -1)),
            "seed": int(record.get("seed", -1)),
            "importance": values / total,
        })
    return fallback, "absolute_oos_outcome_association_fallback"


def _parse_aware_timestamp(value: str, error_code: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (AttributeError, ValueError) as error:
        raise ValueError(error_code) from error
    if parsed.tzinfo is None:
        raise ValueError(error_code)
    return parsed.astimezone(timezone.utc)


def _label_horizon_minutes(
    label_contract: dict[str, Any] | None,
    *,
    required: bool,
) -> int | None:
    raw_value = (
        label_contract.get("horizonMinutes")
        if isinstance(label_contract, dict)
        else None
    )
    if raw_value is None:
        if required:
            raise ValueError("SEQUENCE_LABEL_HORIZON_REQUIRED")
        return None
    if isinstance(raw_value, bool):
        raise ValueError("LABEL_HORIZON_MINUTES_INVALID")
    try:
        numeric_value = float(raw_value)
    except (TypeError, ValueError):
        raise ValueError("LABEL_HORIZON_MINUTES_INVALID") from None
    if (
        not isfinite(numeric_value)
        or numeric_value < 1
        or numeric_value > 10_000
        or not numeric_value.is_integer()
    ):
        raise ValueError("LABEL_HORIZON_MINUTES_INVALID")
    return int(numeric_value)


def _take_optional(values: np.ndarray | None, indices: np.ndarray) -> np.ndarray | None:
    return values[indices] if values is not None else None


def _take_auxiliary_targets(
    values: dict[str, np.ndarray] | None,
    indices: np.ndarray | slice,
) -> dict[str, np.ndarray] | None:
    if values is None:
        return None
    return {name: target[indices] for name, target in values.items()}


def _build_causal_sequence_dataset(
    dataset: Dataset,
    *,
    sequence_length: int,
    cadence_seconds: int,
) -> Dataset:
    """Create target-aligned sequences without crossing symbol/window/gap.

    Each output row ends at its original decision timestamp. Labels, realized
    returns and costs are selected from that end index only.
    """

    if (
        dataset.timestamps is None
        or dataset.symbols is None
        or dataset.sequence_window_ids is None
        or dataset.sequence_available_times is None
    ):
        raise ValueError("TEMPORAL_CNN_SEQUENCE_LINEAGE_REQUIRED")
    if sequence_length < 2 or cadence_seconds < 1:
        raise ValueError("TEMPORAL_CNN_SEQUENCE_CONTRACT_INVALID")

    timestamp_ms = np.asarray(
        [
            int(_parse_aware_timestamp(value, "INVALID_SEQUENCE_TIMESTAMP").timestamp() * 1_000)
            for value in dataset.timestamps
        ],
        dtype=np.int64,
    )
    cadence_ms = cadence_seconds * 1_000
    active_runs: dict[tuple[str, str], list[int]] = {}
    last_timestamp: dict[tuple[str, str], int] = {}
    sequence_windows: list[np.ndarray] = []
    target_indices: list[int] = []
    resets = 0

    for index, (symbol, window_id) in enumerate(
        zip(
            dataset.symbols,
            dataset.sequence_window_ids,
            strict=True,
        )
    ):
        key = (symbol, window_id)
        current_timestamp = int(timestamp_ms[index])
        run = active_runs.setdefault(key, [])
        previous_timestamp = last_timestamp.get(key)
        if (
            previous_timestamp is not None
            and current_timestamp - previous_timestamp != cadence_ms
        ):
            run.clear()
            resets += 1
        run.append(index)
        if len(run) > sequence_length:
            del run[0]
        last_timestamp[key] = current_timestamp
        if len(run) != sequence_length:
            continue
        window = np.asarray(run, dtype=np.int64)
        sequence_windows.append(window)
        target_indices.append(index)

    if not sequence_windows:
        raise ValueError("TEMPORAL_CNN_NO_COMPLETE_CONTIGUOUS_SEQUENCE")
    indices = np.asarray(target_indices, dtype=np.int64)
    base_feature_count = len(dataset.feature_names)
    flattened = np.empty(
        (len(sequence_windows), sequence_length * base_feature_count),
        dtype=np.float32,
    )
    for output_index, window in enumerate(sequence_windows):
        flattened[output_index] = dataset.features[window].reshape(-1)
    labels = dataset.labels[indices]
    label_classes = np.unique(labels)
    if len(label_classes) < 2:
        raise ValueError("TEMPORAL_CNN_SEQUENCE_REQUIRES_TWO_LABEL_CLASSES")
    encoded = np.searchsorted(label_classes, labels).astype(np.int32)
    label_horizon_minutes = int(dataset.holding_period_minutes or 0)
    label_horizon_bars = int(
        ceil((label_horizon_minutes * 60) / cadence_seconds)
    )
    required_purge_bars = sequence_length - 1 + label_horizon_bars
    input_contract: dict[str, Any] = {
        "version": "causal-sequence-v1",
        "kind": "causal_sequence",
        "layout": "BTF",
        "sequence_length": sequence_length,
        "base_feature_count": base_feature_count,
        "flattened_feature_count": sequence_length * base_feature_count,
        "cadence_seconds": cadence_seconds,
        "padding": "none",
        "symbol_local": True,
        "window_local": True,
        "gap_policy": "exact_cadence_reset",
        "normalization": "fold_local_per_base_feature",
        "label_alignment": "sequence_end_index",
        "overlap_policy": "overlapping_context_not_independent_evidence",
        "label_horizon_minutes": label_horizon_minutes,
        "label_horizon_bars": label_horizon_bars,
        "required_purge_bars": required_purge_bars,
        "required_embargo_bars": required_purge_bars,
        "source_row_count": len(dataset.features),
        "sequence_sample_count": len(indices),
        "dropped_source_rows": len(dataset.features) - len(indices),
        "gap_reset_count": resets,
        "research_only": True,
        "execution_allowed": False,
        "fast_profit_auxiliary": (
            {
                "version": dataset.fast_profit_auxiliary_contract_version,
                "target_window_bars": 5,
                "target_alignment": "sequence_end_index",
                "matured_target_only": True,
                "symbol_aware": True,
                "session_aware": False,
                "xau_six_dollar_loss_authority": False,
                "execution_allowed": False,
            }
            if dataset.auxiliary_targets is not None
            else None
        ),
    }
    return Dataset(
        # Keep the expanded tensor compact; the TCN runtime is float32 and
        # converting this potentially large matrix to float64 only doubles RAM.
        features=flattened,
        labels=labels,
        encoded_labels=encoded,
        label_classes=label_classes,
        timestamps=[dataset.timestamps[index] for index in target_indices],
        symbols=[dataset.symbols[index] for index in target_indices],
        returns=_take_optional(dataset.returns, indices),
        transaction_costs=_take_optional(dataset.transaction_costs, indices),
        feature_names=dataset.feature_names,
        returns_long=_take_optional(dataset.returns_long, indices),
        returns_short=_take_optional(dataset.returns_short, indices),
        holding_period_minutes=dataset.holding_period_minutes,
        sequence_window_ids=[
            dataset.sequence_window_ids[index] for index in target_indices
        ],
        sequence_available_times=[
            dataset.sequence_available_times[index] for index in target_indices
        ],
        input_contract=input_contract,
        group_ids=(
            [dataset.group_ids[index] for index in target_indices]
            if dataset.group_ids is not None
            else None
        ),
        state_timestamps=(
            [dataset.state_timestamps[index] for index in target_indices]
            if dataset.state_timestamps is not None
            else None
        ),
        sample_weights=_take_optional(dataset.sample_weights, indices),
        evaluation_sample_weights=_take_optional(
            dataset.evaluation_sample_weights,
            indices,
        ),
        auxiliary_targets=_take_auxiliary_targets(
            dataset.auxiliary_targets,
            indices,
        ),
        fast_profit_auxiliary_contract_version=(
            dataset.fast_profit_auxiliary_contract_version
        ),
        training_symbol=dataset.training_symbol,
    )


def _validate_and_order(
    request: TrainRequest,
    configuration: Settings | None = None,
) -> Dataset:
    configuration = configuration or service_settings
    use_walk_forward = request.validation_mode == "purged_walk_forward" or (
        request.validation_mode == "auto" and request.timestamps is not None
    )
    if request.algorithm in SEQUENCE_ALGORITHMS and not use_walk_forward:
        raise ValueError("SEQUENCE_REQUIRES_PURGED_WALK_FORWARD")
    sample_count = len(request.features)
    if sample_count != len(request.labels):
        raise ValueError("FEATURE_LABEL_LENGTH_MISMATCH")
    if request.timestamps is not None and len(request.timestamps) != sample_count:
        raise ValueError("TIMESTAMP_LENGTH_MISMATCH")
    if request.symbols is not None and len(request.symbols) != sample_count:
        raise ValueError("SYMBOL_LENGTH_MISMATCH")
    # Keep rolling deployments fail-safe: an older worker process may still
    # deserialize the pre-lineage TrainRequest model while a newer trainer
    # module is already running.  Missing observation_ids means the legacy
    # timestamp/symbol identity contract, not an internal AttributeError.
    request_observation_ids = getattr(request, "observation_ids", None)
    if (
        request_observation_ids is not None
        and len(request_observation_ids) != sample_count
    ):
        raise ValueError("OBSERVATION_ID_LENGTH_MISMATCH")
    request_group_ids = getattr(request, "group_ids", None)
    if request_group_ids is not None and len(request_group_ids) != sample_count:
        raise ValueError("GROUP_ID_LENGTH_MISMATCH")
    if request.model_type in EXIT_POLICY_MODEL_TYPES and request_group_ids is None:
        raise ValueError("EXIT_POLICY_GROUP_IDS_REQUIRED")
    request_state_timestamps = getattr(request, "state_timestamps", None)
    if request_state_timestamps is not None and len(request_state_timestamps) != sample_count:
        raise ValueError("STATE_TIMESTAMP_LENGTH_MISMATCH")
    if request.model_type in EXIT_POLICY_MODEL_TYPES and request_state_timestamps is None:
        raise ValueError("EXIT_POLICY_STATE_TIMESTAMPS_REQUIRED")
    request_sample_weights = getattr(request, "sample_weights", None)
    if request_sample_weights is not None and len(request_sample_weights) != sample_count:
        raise ValueError("SAMPLE_WEIGHT_LENGTH_MISMATCH")
    request_evaluation_sample_weights = getattr(
        request,
        "evaluation_sample_weights",
        None,
    )
    if (
        request_evaluation_sample_weights is not None
        and len(request_evaluation_sample_weights) != sample_count
    ):
        raise ValueError("EVALUATION_SAMPLE_WEIGHT_LENGTH_MISMATCH")
    request_auxiliary_targets = getattr(request, "auxiliary_targets", None)
    auxiliary_targets: dict[str, np.ndarray] | None = None
    auxiliary_contract_version: str | None = None
    if request_auxiliary_targets is not None:
        if request.algorithm not in SEQUENCE_ALGORITHMS:
            raise ValueError(
                "FAST_PROFIT_AUXILIARY_REQUIRES_SEQUENCE_ALGORITHM"
            )
        auxiliary_contract_version = getattr(
            request_auxiliary_targets,
            "contract_version",
            None,
        )
        if auxiliary_contract_version not in {
            "fast-profit-multitask-sequence-v1",
            "fast-profit-multitask-sequence-v2",
        }:
            raise ValueError("FAST_PROFIT_AUXILIARY_CONTRACT_VERSION_MISMATCH")
        raw_auxiliary = {
            name: value
            for name in (
                "fast_profit_bars_to_1r",
                "fast_profit_bars_to_1p5r",
                "fast_profit_bars_to_2r",
                "fast_profit_direction",
                "max_favorable_move_r",
                "max_adverse_move_r",
            )
            if (value := getattr(request_auxiliary_targets, name, None))
            is not None
        }
        auxiliary_targets = TemporalConvClassifier._prepare_auxiliary_targets(
            raw_auxiliary,
            sample_count,
        )
        half_r_source = getattr(
            request_auxiliary_targets,
            "fast_profit_bars_to_0p5r",
            None,
        )
        if auxiliary_contract_version == "fast-profit-multitask-sequence-v2":
            if half_r_source is None:
                raise ValueError("FAST_PROFIT_V2_HALF_R_TARGET_REQUIRED")
            half_r = np.asarray(half_r_source, dtype=np.float64)
            if (
                half_r.ndim != 1
                or len(half_r) != sample_count
                or not np.isfinite(half_r).all()
                or np.any(half_r < 0)
                or np.any(half_r > 5)
                or not np.equal(half_r, np.floor(half_r)).all()
            ):
                raise ValueError("FAST_PROFIT_HALF_R_TARGET_INVALID")
            half_r = half_r.astype(np.int64)
            bars_to_1r = auxiliary_targets["fast_profit_bars_to_1r"]
            if np.any(
                (bars_to_1r > 0)
                & ((half_r == 0) | (half_r > bars_to_1r))
            ):
                raise ValueError("FAST_PROFIT_HALF_R_HIERARCHY_INVALID")
            auxiliary_targets["fast_profit_bars_to_0p5r"] = half_r
    if request.returns is not None and len(request.returns) != sample_count:
        raise ValueError("RETURN_LENGTH_MISMATCH")
    if request.returns_long is not None and len(request.returns_long) != sample_count:
        raise ValueError("LONG_RETURN_LENGTH_MISMATCH")
    if request.returns_short is not None and len(request.returns_short) != sample_count:
        raise ValueError("SHORT_RETURN_LENGTH_MISMATCH")
    if request.transaction_costs is not None and len(request.transaction_costs) != sample_count:
        raise ValueError("TRANSACTION_COST_LENGTH_MISMATCH")
    if request.sequence_window_ids is not None and len(request.sequence_window_ids) != sample_count:
        raise ValueError("SEQUENCE_WINDOW_ID_LENGTH_MISMATCH")
    if request.sequence_available_times is not None and len(request.sequence_available_times) != sample_count:
        raise ValueError("SEQUENCE_AVAILABLE_TIME_LENGTH_MISMATCH")

    # The tabular boosters accept float32 natively.  Keeping their feature
    # matrix compact avoids a second 25+ MiB reorder buffer on a small
    # Windows service while leaving the numerically sensitive sklearn/neural
    # paths on float64/their own explicit dtype contracts.
    feature_dtype = (
        np.float32
        if request.algorithm in {"lightgbm", "lightgbm_hurdle", "xgboost"}
        else np.float64
    )
    features = np.asarray(request.features, dtype=feature_dtype)
    if features.ndim != 2 or features.shape[1] == 0:
        raise ValueError("FEATURE_MATRIX_MUST_BE_RECTANGULAR")
    if not np.isfinite(features).all():
        raise ValueError("FEATURES_MUST_BE_FINITE")

    labels = np.asarray(request.labels, dtype=np.int8)
    label_classes = np.unique(labels)
    if len(label_classes) < 2:
        raise ValueError("AT_LEAST_TWO_LABEL_CLASSES_REQUIRED")
    encoded = np.searchsorted(label_classes, labels).astype(np.int32)

    feature_names = request.feature_names or [
        f"feature_{index}" for index in range(features.shape[1])
    ]
    if len(feature_names) != features.shape[1]:
        raise ValueError("FEATURE_NAME_COUNT_MISMATCH")
    if len(set(feature_names)) != len(feature_names):
        raise ValueError("FEATURE_NAMES_MUST_BE_UNIQUE")
    if any(not name.strip() for name in feature_names):
        raise ValueError("FEATURE_NAMES_MUST_BE_NONEMPTY")

    returns = (
        np.asarray(request.returns, dtype=np.float64)
        if request.returns is not None
        else None
    )
    if returns is not None and not np.isfinite(returns).all():
        raise ValueError("RETURNS_MUST_BE_FINITE")
    returns_long = (
        np.asarray(request.returns_long, dtype=np.float64)
        if request.returns_long is not None
        else None
    )
    returns_short = (
        np.asarray(request.returns_short, dtype=np.float64)
        if request.returns_short is not None
        else None
    )
    if returns_long is not None and not np.isfinite(returns_long).all():
        raise ValueError("LONG_RETURNS_MUST_BE_FINITE")
    if returns_short is not None and not np.isfinite(returns_short).all():
        raise ValueError("SHORT_RETURNS_MUST_BE_FINITE")
    transaction_costs = (
        np.asarray(request.transaction_costs, dtype=np.float64)
        if request.transaction_costs is not None
        else None
    )
    if transaction_costs is not None and (
        not np.isfinite(transaction_costs).all() or np.any(transaction_costs < 0)
    ):
        raise ValueError("TRANSACTION_COSTS_MUST_BE_NON_NEGATIVE_AND_FINITE")
    sample_weights = (
        np.asarray(request_sample_weights, dtype=np.float64)
        if request_sample_weights is not None
        else None
    )
    if sample_weights is not None and (
        not np.isfinite(sample_weights).all() or np.any(sample_weights <= 0)
    ):
        raise ValueError("SAMPLE_WEIGHTS_MUST_BE_POSITIVE_AND_FINITE")
    evaluation_sample_weights = (
        np.asarray(request_evaluation_sample_weights, dtype=np.float64)
        if request_evaluation_sample_weights is not None
        else None
    )
    if evaluation_sample_weights is not None and (
        not np.isfinite(evaluation_sample_weights).all()
        or np.any(evaluation_sample_weights <= 0)
    ):
        raise ValueError(
            "EVALUATION_SAMPLE_WEIGHTS_MUST_BE_POSITIVE_AND_FINITE"
        )

    timestamps = list(request.timestamps) if request.timestamps is not None else None
    symbols = list(request.symbols) if request.symbols is not None else None
    training_symbol = validate_symbol_aware_training_contract(
        model_type=request.model_type,
        state_version=request.state_version,
        feature_set_version=request.feature_set_version,
        feature_names=feature_names,
        features=features,
        symbols=symbols,
        training_symbol=getattr(request, "training_symbol", None),
    )
    if request.model_type in EXIT_POLICY_MODEL_TYPES:
        training_symbol = normalize_unified_training_symbol(
            getattr(request, "training_symbol", None)
        )
        if symbols is None or len(symbols) != len(features):
            raise ValueError("EXIT_POLICY_SYMBOL_LINEAGE_REQUIRED")
        normalized_exit_symbols = [
            str(value).strip().upper() for value in symbols
        ]
        if set(normalized_exit_symbols) != {training_symbol}:
            raise ValueError("EXIT_POLICY_POOLED_SYMBOL_TRAINING_FORBIDDEN")
        symbols = normalized_exit_symbols
    holding_period_minutes = _label_horizon_minutes(
        request.label_contract,
        required=(
            request.algorithm in SEQUENCE_ALGORITHMS
            or is_symbol_scoped_unified_model(request.model_type)
        ),
    )
    if is_symbol_scoped_unified_model(request.model_type):
        expected_horizon_minutes = (
            int(
                str(request.model_type)
                .removeprefix("unified_market_")
                .removesuffix("m")
            )
            if is_primary_unified_model(request.model_type)
            else 5
        )
        if holding_period_minutes != expected_horizon_minutes:
            raise ValueError("UNIFIED_HORIZON_CONTRACT_MISMATCH")
    observation_ids = (
        [str(value).strip() for value in request_observation_ids]
        if request_observation_ids is not None
        else None
    )
    group_ids = (
        [str(value).strip() for value in request_group_ids]
        if request_group_ids is not None
        else None
    )
    state_timestamps = (
        [str(value).strip() for value in request_state_timestamps]
        if request_state_timestamps is not None
        else None
    )
    if (
        request.model_type in EXIT_POLICY_MODEL_TYPES
        and sample_weights is None
        and group_ids is not None
    ):
        episode_lengths: dict[str, int] = {}
        for group in group_ids:
            episode_lengths[group] = episode_lengths.get(group, 0) + 1
        scale = sample_count / max(1, len(episode_lengths))
        sample_weights = np.asarray(
            [scale / max(1, episode_lengths[group]) for group in group_ids],
            dtype=np.float64,
        )
    if observation_ids is not None:
        if any(not value for value in observation_ids):
            raise ValueError("OBSERVATION_IDS_MUST_BE_NONEMPTY")
        if len(set(observation_ids)) != len(observation_ids):
            raise ValueError("DUPLICATE_OBSERVATION_ID")
    if group_ids is not None and any(not value for value in group_ids):
        raise ValueError("GROUP_IDS_MUST_BE_NONEMPTY")
    if state_timestamps is not None and any(not value for value in state_timestamps):
        raise ValueError("STATE_TIMESTAMPS_MUST_BE_NONEMPTY")
    sequence_window_ids = (
        list(request.sequence_window_ids)
        if request.sequence_window_ids is not None
        else None
    )
    sequence_available_times = (
        list(request.sequence_available_times)
        if request.sequence_available_times is not None
        else None
    )
    if request.algorithm in SEQUENCE_ALGORITHMS:
        if timestamps is None or symbols is None:
            raise ValueError("TEMPORAL_CNN_TIMESTAMPS_AND_SYMBOLS_REQUIRED")
        if sequence_window_ids is None or sequence_available_times is None:
            raise ValueError("TEMPORAL_CNN_SEQUENCE_LINEAGE_REQUIRED")
        if request.feature_names is None:
            raise ValueError("SEQUENCE_FEATURE_NAMES_REQUIRED")
        if request.state_version is None or request.feature_set_version is None:
            raise ValueError("SEQUENCE_STATE_CONTRACT_REQUIRED")
        if any(not str(value).strip() for value in sequence_window_ids):
            raise ValueError("SEQUENCE_WINDOW_IDS_MUST_BE_NONEMPTY")
        if (
            auxiliary_targets is not None
            and _label_horizon_minutes(request.label_contract, required=True) != 5
        ):
            raise ValueError("FAST_PROFIT_AUXILIARY_REQUIRES_FIVE_MINUTE_HORIZON")
    if timestamps is not None:
        parsed: list[datetime] = []
        for value in timestamps:
            try:
                timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
            except ValueError as error:
                raise ValueError("INVALID_TIMESTAMP") from error
            if (
                use_walk_forward
                and timestamp.tzinfo is None
            ):
                raise ValueError("TIMEZONE_AWARE_TIMESTAMPS_REQUIRED")
            parsed.append(
                timestamp.astimezone(timezone.utc)
                if timestamp.tzinfo is not None
                else timestamp
            )
        normalized_timestamps = [
            value.isoformat().replace("+00:00", "Z") for value in parsed
        ]
        if use_walk_forward:
            if symbols is not None and any(
                not str(symbol).strip() for symbol in symbols
            ):
                raise ValueError("SYMBOLS_MUST_BE_NONEMPTY")
            observation_keys = (
                observation_ids
                if observation_ids is not None
                else (
                    [
                        (
                            normalized_timestamps[index],
                            symbols[index].strip().upper(),
                        )
                        for index in range(sample_count)
                    ]
                    if symbols is not None
                    else [(value, "") for value in normalized_timestamps]
                )
            )
            if len(set(observation_keys)) != len(observation_keys):
                raise ValueError("DUPLICATE_TIMESTAMP_SYMBOL_OBSERVATION")
        parsed_state_timestamps: list[datetime] | None = None
        if state_timestamps is not None:
            parsed_state_timestamps = [
                _parse_aware_timestamp(value, "INVALID_STATE_TIMESTAMP")
                for value in state_timestamps
            ]
            if any(
                parsed_state_timestamps[index] > parsed[index]
                for index in range(sample_count)
            ):
                raise ValueError("STATE_TIMESTAMP_AFTER_LABEL_AVAILABILITY")
        if group_ids is not None and parsed_state_timestamps is not None:
            order = np.asarray(sorted(
                range(sample_count),
                key=lambda index: (
                    parsed[index].timestamp(),
                    group_ids[index],
                    parsed_state_timestamps[index].timestamp(),
                    index,
                ),
            ), dtype=np.int64)
        else:
            order = np.argsort(np.asarray([value.timestamp() for value in parsed]), kind="stable")
        features = features[order]
        labels = labels[order]
        encoded = encoded[order]
        timestamps = [normalized_timestamps[int(index)] for index in order]
        if symbols is not None:
            symbols = [symbols[int(index)].strip().upper() for index in order]
        if observation_ids is not None:
            observation_ids = [
                observation_ids[int(index)] for index in order
            ]
        if group_ids is not None:
            group_ids = [group_ids[int(index)] for index in order]
        if state_timestamps is not None:
            state_timestamps = [state_timestamps[int(index)] for index in order]
        if sequence_window_ids is not None:
            sequence_window_ids = [
                str(sequence_window_ids[int(index)]).strip() for index in order
            ]
        if sequence_available_times is not None:
            normalized_available_times: list[str] = []
            for original_index in order:
                available = _parse_aware_timestamp(
                    sequence_available_times[int(original_index)],
                    "INVALID_SEQUENCE_AVAILABLE_TIME",
                )
                target = parsed[int(original_index)]
                if available > target:
                    raise ValueError("SEQUENCE_AVAILABLE_AFTER_DECISION_TIME")
                normalized_available_times.append(
                    available.isoformat().replace("+00:00", "Z")
                )
            sequence_available_times = normalized_available_times
        if returns is not None:
            returns = returns[order]
        if returns_long is not None:
            returns_long = returns_long[order]
        if returns_short is not None:
            returns_short = returns_short[order]
        if transaction_costs is not None:
            transaction_costs = transaction_costs[order]
        if sample_weights is not None:
            sample_weights = sample_weights[order]
        if evaluation_sample_weights is not None:
            evaluation_sample_weights = evaluation_sample_weights[order]
        if auxiliary_targets is not None:
            auxiliary_targets = {
                name: target[order]
                for name, target in auxiliary_targets.items()
            }
    elif use_walk_forward:
        raise ValueError("WALK_FORWARD_TIMESTAMPS_REQUIRED")

    dataset = Dataset(
        features=features,
        labels=labels,
        encoded_labels=encoded,
        label_classes=label_classes,
        timestamps=timestamps,
        symbols=symbols,
        returns=returns,
        transaction_costs=transaction_costs,
        feature_names=feature_names,
        returns_long=returns_long,
        returns_short=returns_short,
        holding_period_minutes=holding_period_minutes,
        sequence_window_ids=sequence_window_ids,
        sequence_available_times=sequence_available_times,
        group_ids=group_ids,
        state_timestamps=state_timestamps,
        sample_weights=sample_weights,
        evaluation_sample_weights=evaluation_sample_weights,
        auxiliary_targets=auxiliary_targets,
        fast_profit_auxiliary_contract_version=auxiliary_contract_version,
        training_symbol=training_symbol,
    )
    if request.algorithm not in SEQUENCE_ALGORITHMS:
        return dataset
    sequence_length = (
        request.sequence_length
        if request.sequence_length is not None
        else configuration.model_tcn_sequence_length
    )
    cadence_seconds = (
        request.sequence_cadence_seconds
        if request.sequence_cadence_seconds is not None
        else configuration.model_tcn_cadence_seconds
    )
    label_horizon_bars = int(
        ceil(
            (int(dataset.holding_period_minutes or 0) * 60)
            / cadence_seconds
        )
    )
    required_purge_bars = sequence_length - 1 + label_horizon_bars
    if request.purge_bars is None or request.purge_bars < required_purge_bars:
        raise ValueError(
            "TEMPORAL_CNN_PURGE_MUST_COVER_LOOKBACK_PLUS_LABEL_HORIZON"
        )
    return _build_causal_sequence_dataset(
        dataset,
        sequence_length=sequence_length,
        cadence_seconds=cadence_seconds,
    )


def _purged_split(
    sample_count: int,
    validation_fraction: float,
    test_fraction: float,
    purge_gap_samples: int,
) -> PurgedSplit:
    if not 0 < validation_fraction < 0.5:
        raise ValueError("INVALID_VALIDATION_SPLIT")
    if not 0 < test_fraction < 0.5:
        raise ValueError("INVALID_TEST_SPLIT")
    if validation_fraction + test_fraction >= 0.75:
        raise ValueError("TRAINING_SPLIT_TOO_SMALL")

    gap = min(purge_gap_samples, max(0, (sample_count - 3) // 4))
    usable = sample_count - (2 * gap)
    validation_count = max(1, int(usable * validation_fraction))
    test_count = max(1, int(usable * test_fraction))
    train_count = usable - validation_count - test_count
    if train_count < 2:
        raise ValueError("INSUFFICIENT_SAMPLES_AFTER_PURGE")

    validation_start = train_count + gap
    test_start = validation_start + validation_count + gap
    return PurgedSplit(
        train=slice(0, train_count),
        validation=slice(validation_start, validation_start + validation_count),
        test=slice(test_start, test_start + test_count),
        purge_gap_samples=gap,
    )


def _purged_timestamp_split(
    timestamps: list[str],
    validation_fraction: float,
    test_fraction: float,
    purge_bars: int,
) -> PurgedSplit:
    """Split on timestamp groups so simultaneous symbols never cross a boundary."""
    if not timestamps:
        raise ValueError("TIMESTAMPS_REQUIRED")
    group_starts = [0]
    for index in range(1, len(timestamps)):
        if timestamps[index] != timestamps[index - 1]:
            group_starts.append(index)
    group_count = len(group_starts)
    gap = min(purge_bars, max(0, (group_count - 3) // 4))
    usable_groups = group_count - (2 * gap)
    validation_groups = max(1, int(usable_groups * validation_fraction))
    test_groups = max(1, int(usable_groups * test_fraction))
    train_groups = usable_groups - validation_groups - test_groups
    if train_groups < 2:
        raise ValueError("INSUFFICIENT_TIMESTAMP_GROUPS_AFTER_PURGE")

    def sample_index(group_index: int) -> int:
        return group_starts[group_index] if group_index < group_count else len(timestamps)

    validation_group_start = train_groups + gap
    test_group_start = validation_group_start + validation_groups + gap
    return PurgedSplit(
        train=slice(0, sample_index(train_groups)),
        validation=slice(
            sample_index(validation_group_start),
            sample_index(validation_group_start + validation_groups),
        ),
        test=slice(sample_index(test_group_start), len(timestamps)),
        purge_gap_samples=sample_index(train_groups + gap) - sample_index(train_groups),
    )


def _decode(encoded: np.ndarray, label_classes: np.ndarray) -> np.ndarray:
    indices = np.asarray(encoded, dtype=np.int64)
    return label_classes[indices]


def _thresholded_predictions(
    probabilities: np.ndarray,
    model_classes: np.ndarray,
    label_classes: np.ndarray,
    decision_threshold: float,
) -> np.ndarray:
    """Convert probabilities to encoded classes while allowing a no-trade decision.

    For the three-class {-1, 0, 1} model, activation compares the signed
    ``P(best direction) - P(no trade)`` margin with ``decision_threshold``.
    The threshold is calibrated on calibration data only and then frozen for
    validation and the locked test split.
    """
    probabilities = np.asarray(probabilities, dtype=np.float64)
    model_classes = np.asarray(model_classes, dtype=np.int64)
    decoded_model_classes = _decode(model_classes, label_classes)
    flat_columns = np.flatnonzero(decoded_model_classes == 0)
    directional_columns = np.flatnonzero(decoded_model_classes != 0)
    if len(flat_columns) != 1 or len(directional_columns) < 1:
        return model_classes[np.argmax(probabilities, axis=1)]

    flat_column = int(flat_columns[0])
    best_direction_offsets = np.argmax(
        probabilities[:, directional_columns],
        axis=1,
    )
    best_direction_columns = directional_columns[best_direction_offsets]
    row_indices = np.arange(len(probabilities))
    directional_probability = probabilities[row_indices, best_direction_columns]
    flat_probability = probabilities[:, flat_column]
    active = (directional_probability - flat_probability) >= decision_threshold
    return np.where(
        active,
        model_classes[best_direction_columns],
        model_classes[flat_column],
    ).astype(np.int64)


def _signed_threshold_candidates(
    probabilities: np.ndarray,
    model_classes: np.ndarray,
    label_classes: np.ndarray,
    settings: Settings,
    minimum_active: int,
    maximum_active: int,
) -> np.ndarray:
    """Return bounded signed margins derived only from calibration scores.

    A fixed non-negative grid cannot recover rare directional observations
    when the no-trade class remains the largest probability.  Keep the
    configured grid for continuity, then add deterministic calibration-score
    cut points spanning the allowed activity band.  No validation or locked
    holdout value enters this calculation.
    """

    lower = float(settings.model_decision_threshold_min)
    upper = float(settings.model_decision_threshold_max)
    steps = max(2, settings.model_decision_threshold_steps)
    configured = np.linspace(lower, upper, steps, dtype=np.float64)

    decoded_model_classes = _decode(model_classes, label_classes)
    flat_columns = np.flatnonzero(decoded_model_classes == 0)
    directional_columns = np.flatnonzero(decoded_model_classes != 0)
    if len(flat_columns) != 1 or len(directional_columns) < 1:
        return configured

    probabilities = np.asarray(probabilities, dtype=np.float64)
    best_direction_columns = directional_columns[
        np.argmax(probabilities[:, directional_columns], axis=1)
    ]
    row_indices = np.arange(len(probabilities))
    margins = (
        probabilities[row_indices, best_direction_columns]
        - probabilities[:, int(flat_columns[0])]
    )
    ordered = np.sort(margins)[::-1]
    if len(ordered) == 0:
        return configured

    target_counts = np.unique(
        np.rint(
            np.linspace(
                max(1, minimum_active),
                max(1, maximum_active),
                steps,
            )
        ).astype(np.int64)
    )
    data_driven: list[float] = []
    for raw_count in target_counts:
        count = int(min(len(ordered), max(1, raw_count)))
        selected_margin = float(ordered[count - 1])
        if count < len(ordered):
            next_margin = float(ordered[count])
            # A midpoint gives exactly ``count`` active rows when the boundary
            # is not tied. Tied scores are filtered by the activity band below.
            threshold = (
                (selected_margin + next_margin) / 2.0
                if selected_margin > next_margin
                else selected_margin
            )
        else:
            threshold = float(np.nextafter(selected_margin, -np.inf))
        if lower <= threshold <= upper:
            data_driven.append(threshold)

    return np.unique(
        np.asarray(
            [*configured.tolist(), *data_driven, 0.0],
            dtype=np.float64,
        )
    )


def _exit_thresholded_predictions(
    probabilities: np.ndarray,
    model_classes: np.ndarray,
    label_classes: np.ndarray,
    exit_probability_threshold: float,
) -> np.ndarray:
    """Map a binary exit policy to HOLD/EXIT without inventing a short trade."""

    probabilities = np.asarray(probabilities, dtype=np.float64)
    model_classes = np.asarray(model_classes, dtype=np.int64)
    decoded = _decode(model_classes, label_classes)
    exit_columns = np.flatnonzero(decoded == 1)
    hold_columns = np.flatnonzero(decoded == -1)
    if len(exit_columns) != 1 or len(hold_columns) != 1:
        raise ValueError("EXIT_POLICY_REQUIRES_HOLD_AND_EXIT_CLASSES")
    exit_column = int(exit_columns[0])
    hold_column = int(hold_columns[0])
    threshold = min(.99, max(.50, float(exit_probability_threshold)))
    return np.where(
        probabilities[:, exit_column] >= threshold,
        model_classes[exit_column],
        model_classes[hold_column],
    ).astype(np.int64)


def _exit_policy_replay_metrics(
    prefix: str,
    predictions: np.ndarray,
    overlay_improvements_r: np.ndarray,
    group_ids: list[str],
    transaction_costs: np.ndarray | None = None,
) -> dict[str, float]:
    """Replay one causal terminal decision per completed position.

    Rows are ordered position states. HOLD keeps the episode alive; only the
    first EXIT prediction can realize that state's net-R improvement over the
    actual deterministic baseline exit.
    Remaining rows from that position are ignored rather than counted as new
    trades. This prevents the generic direction evaluator from compounding
    correlated position observations as independent percentage returns.
    """

    decisions = np.asarray(predictions, dtype=np.int8)
    advantages = np.asarray(overlay_improvements_r, dtype=np.float64)
    if len(decisions) != len(advantages) or len(group_ids) != len(decisions):
        raise ValueError("EXIT_POLICY_REPLAY_LENGTH_MISMATCH")
    costs = (
        np.asarray(transaction_costs, dtype=np.float64)
        if transaction_costs is not None
        else np.zeros(len(decisions), dtype=np.float64)
    )
    if len(costs) != len(decisions):
        raise ValueError("EXIT_POLICY_REPLAY_COST_LENGTH_MISMATCH")

    ordered_groups: dict[str, list[int]] = {}
    for index, raw_group in enumerate(group_ids):
        group = str(raw_group).strip()
        if not group:
            raise ValueError("GROUP_IDS_MUST_BE_NONEMPTY")
        ordered_groups.setdefault(group, []).append(index)

    improvements: list[float] = []
    acted_improvements: list[float] = []
    for indices in ordered_groups.values():
        exit_index = next(
            (index for index in indices if int(decisions[index]) == 1),
            None,
        )
        if exit_index is None:
            improvements.append(0.0)
            continue
        improvement = float(advantages[exit_index] - costs[exit_index])
        improvements.append(improvement)
        acted_improvements.append(improvement)

    all_values = np.asarray(improvements, dtype=np.float64)
    acted_values = np.asarray(acted_improvements, dtype=np.float64)
    worst_count = max(1, int(ceil(len(acted_values) * .10))) if len(acted_values) else 0
    worst_decile = (
        float(np.mean(np.sort(acted_values)[:worst_count]))
        if worst_count
        else 0.0
    )
    def lower_mean_confidence(values: np.ndarray) -> float:
        if len(values) < 2:
            return -1_000_000_000.0
        return float(
            np.mean(values)
            - 1.645 * (np.std(values, ddof=1) / np.sqrt(len(values)))
        )

    def wilson_upper(successes: int, trials: int) -> float:
        if trials <= 0:
            return 1.0
        z = 1.645
        rate = successes / trials
        denominator = 1.0 + (z * z / trials)
        center = rate + (z * z / (2.0 * trials))
        radius = z * np.sqrt(
            (rate * (1.0 - rate) / trials)
            + (z * z / (4.0 * trials * trials))
        )
        return float(min(1.0, (center + radius) / denominator))

    harmful_actions = int(np.sum(acted_values < 0))
    return {
        f"{prefix}_exit_group_count": float(len(all_values)),
        f"{prefix}_exit_action_count": float(len(acted_values)),
        f"{prefix}_exit_action_rate": float(len(acted_values) / max(1, len(all_values))),
        f"{prefix}_exit_total_improvement_r": float(np.sum(all_values)),
        f"{prefix}_exit_mean_improvement_r": float(np.mean(all_values)) if len(all_values) else 0.0,
        f"{prefix}_exit_mean_acted_improvement_r": float(np.mean(acted_values)) if len(acted_values) else 0.0,
        f"{prefix}_exit_mean_improvement_r_lower_95": lower_mean_confidence(all_values),
        f"{prefix}_exit_mean_acted_improvement_r_lower_95": lower_mean_confidence(acted_values),
        f"{prefix}_exit_median_acted_improvement_r": float(np.median(acted_values)) if len(acted_values) else 0.0,
        f"{prefix}_exit_beneficial_action_rate": float(np.mean(acted_values > 0)) if len(acted_values) else 0.0,
        f"{prefix}_exit_harmful_action_rate": float(np.mean(acted_values < 0)) if len(acted_values) else 0.0,
        f"{prefix}_exit_harmful_action_rate_upper_95": wilson_upper(
            harmful_actions,
            len(acted_values),
        ),
        f"{prefix}_exit_worst_decile_mean_r": worst_decile,
    }


def _classification_metrics(
    prefix: str,
    actual_encoded: np.ndarray,
    predicted_encoded: np.ndarray,
    probabilities: np.ndarray,
    model_classes: np.ndarray,
    sample_weight: np.ndarray | None = None,
    flat_encoded_class: int | None = None,
) -> dict[str, float]:
    labels = np.asarray(model_classes)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    expected_shape = (len(actual_encoded), len(labels))
    if probabilities.shape != expected_shape:
        raise ValueError("CLASSIFICATION_PROBABILITY_SHAPE_MISMATCH")
    if (
        not np.isfinite(probabilities).all()
        or np.any(probabilities < 0)
    ):
        raise ValueError("CLASSIFICATION_PROBABILITIES_INVALID")
    row_sums = probabilities.sum(axis=1, keepdims=True)
    if not np.isfinite(row_sums).all() or np.any(row_sums <= 0):
        raise ValueError("CLASSIFICATION_PROBABILITY_MASS_INVALID")
    probabilities = probabilities / row_sums
    weights = (
        np.asarray(sample_weight, dtype=np.float64)
        if sample_weight is not None
        else None
    )
    if weights is not None and (
        len(weights) != len(actual_encoded)
        or not np.isfinite(weights).all()
        or np.any(weights <= 0)
    ):
        raise ValueError("CLASSIFICATION_SAMPLE_WEIGHTS_INVALID")
    if not np.isin(np.asarray(actual_encoded), labels).all():
        raise ValueError("CLASSIFICATION_ACTUAL_LABEL_NOT_IN_MODEL_CLASSES")
    output = {
        f"{prefix}_accuracy": float(accuracy_score(actual_encoded, predicted_encoded, sample_weight=weights)),
        f"{prefix}_balanced_accuracy": float(
            balanced_accuracy_score(actual_encoded, predicted_encoded, sample_weight=weights)
        ),
        f"{prefix}_f1_macro": float(
            f1_score(actual_encoded, predicted_encoded, average="macro", zero_division=0, sample_weight=weights)
        ),
        f"{prefix}_f1_weighted": float(
            f1_score(
                actual_encoded,
                predicted_encoded,
                average="weighted",
                zero_division=0,
                sample_weight=weights,
            )
        ),
        f"{prefix}_precision_macro": float(
            precision_score(
                actual_encoded,
                predicted_encoded,
                average="macro",
                zero_division=0,
                sample_weight=weights,
            )
        ),
        f"{prefix}_recall_macro": float(
            recall_score(
                actual_encoded,
                predicted_encoded,
                average="macro",
                zero_division=0,
                sample_weight=weights,
            )
        ),
    }
    output[f"{prefix}_log_loss"] = float(
        log_loss(actual_encoded, probabilities, labels=labels, sample_weight=weights)
    )
    if (
        probabilities.ndim == 2
        and probabilities.shape == (len(actual_encoded), len(labels))
        and len(actual_encoded) > 0
    ):
        one_hot = (
            np.asarray(actual_encoded)[:, None] == labels[None, :]
        ).astype(np.float64)
        output[f"{prefix}_brier_score"] = float(
            np.average(
                np.sum((probabilities - one_hot) ** 2, axis=1),
                weights=weights,
            )
        )
        confidence = np.max(probabilities, axis=1)
        predicted_columns = np.argmax(probabilities, axis=1)
        predicted_labels = labels[predicted_columns]
        correctness = (
            predicted_labels == np.asarray(actual_encoded)
        ).astype(np.float64)
        calibration_error = 0.0
        # Fixed bins keep the metric comparable between algorithms and runs.
        for lower in np.linspace(0.0, 0.9, 10):
            upper = lower + 0.1
            in_bin = (confidence >= lower) & (
                confidence <= upper if upper >= 1.0 else confidence < upper
            )
            if not np.any(in_bin):
                continue
            bin_weight = (
                float(np.sum(weights[in_bin]) / np.sum(weights))
                if weights is not None
                else float(np.mean(in_bin))
            )
            calibration_error += bin_weight * abs(
                float(np.average(correctness[in_bin], weights=weights[in_bin] if weights is not None else None))
                - float(np.average(confidence[in_bin], weights=weights[in_bin] if weights is not None else None))
            )
        output[f"{prefix}_expected_calibration_error"] = float(
            calibration_error
        )
        output[f"{prefix}_mean_confidence"] = float(
            np.average(confidence, weights=weights)
        )
    try:
        if len(labels) == 2:
            output[f"{prefix}_roc_auc"] = float(
                roc_auc_score(actual_encoded, probabilities[:, 1], sample_weight=weights)
            )
            positive = actual_encoded == labels[1]
            output[f"{prefix}_positive_count"] = float(np.sum(positive))
            output[f"{prefix}_positive_rate"] = float(
                np.average(positive, weights=weights)
            )
            output[f"{prefix}_average_precision"] = float(
                average_precision_score(
                    positive.astype(np.int8),
                    probabilities[:, 1],
                    sample_weight=weights,
                )
            )
        else:
            output[f"{prefix}_roc_auc_ovr_macro"] = float(
                roc_auc_score(
                    actual_encoded,
                    probabilities,
                    labels=labels,
                    multi_class="ovr",
                    average="macro",
                    sample_weight=weights,
                )
            )
    except ValueError:
        output[
            f"{prefix}_roc_auc" if len(labels) == 2 else f"{prefix}_roc_auc_ovr_macro"
        ] = 0.0
    if flat_encoded_class is not None and flat_encoded_class in labels:
        flat_column = int(np.flatnonzero(labels == flat_encoded_class)[0])
        actual_active = (
            np.asarray(actual_encoded) != flat_encoded_class
        ).astype(np.int8)
        predicted_active = (
            np.asarray(predicted_encoded) != flat_encoded_class
        ).astype(np.int8)
        active_probability = 1.0 - probabilities[:, flat_column]
        output[f"{prefix}_active_rate"] = float(
            np.average(actual_active, weights=weights)
        )
        output[f"{prefix}_predicted_active_rate"] = float(
            np.average(predicted_active, weights=weights)
        )
        output[f"{prefix}_active_precision"] = float(
            precision_score(
                actual_active,
                predicted_active,
                zero_division=0,
                sample_weight=weights,
            )
        )
        output[f"{prefix}_active_recall"] = float(
            recall_score(
                actual_active,
                predicted_active,
                zero_division=0,
                sample_weight=weights,
            )
        )
        if len(np.unique(actual_active)) == 2:
            output[f"{prefix}_active_pr_auc"] = float(
                average_precision_score(
                    actual_active,
                    active_probability,
                    sample_weight=weights,
                )
            )
            output[f"{prefix}_active_metrics_available"] = 1.0
        else:
            output[f"{prefix}_active_pr_auc"] = 0.0
            output[f"{prefix}_active_metrics_available"] = 0.0
    return output


def _sanitize_metrics(
    metrics: dict[str, float],
) -> tuple[dict[str, float], list[str]]:
    """Keep the public metric contract JSON-safe and fail-closed.

    Some sklearn metrics return NaN (with a warning rather than an exception)
    when a chronological evaluation window contains only one observed class.
    Those values must never make the HTTP response or artifact invalid.  A
    neutral numeric placeholder preserves the typed metrics contract while the
    returned field names force the model quality gate to reject the run.
    """

    sanitized: dict[str, float] = {}
    non_finite: list[str] = []
    for name, raw_value in metrics.items():
        try:
            value = float(raw_value)
        except (TypeError, ValueError):
            value = 0.0
            non_finite.append(name)
        else:
            if not isfinite(value):
                value = 0.0
                non_finite.append(name)
        sanitized[name] = value
    return sanitized, sorted(set(non_finite))


def _json_safe(value: Any) -> Any:
    """Recursively replace non-finite metadata values with JSON null."""

    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float):
        return value if isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    return value


def _direction(labels: np.ndarray, all_label_classes: np.ndarray) -> np.ndarray:
    if set(int(value) for value in all_label_classes.tolist()) <= {0, 1}:
        return np.where(labels == 1, 1.0, -1.0)
    return labels.astype(np.float64)


def _strategy_return_path(
    predictions: np.ndarray,
    realized_returns: np.ndarray,
    all_label_classes: np.ndarray,
    transaction_cost_bps: float,
    transaction_costs: np.ndarray | None = None,
    returns_long: np.ndarray | None = None,
    returns_short: np.ndarray | None = None,
    timestamps: list[str] | None = None,
    symbols: list[str] | None = None,
    holding_period_minutes: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    directions = _direction(predictions, all_label_classes)
    # Do not compound overlapping hypothetical M1 entries.  The evaluator is
    # deliberately conservative: one position per symbol remains occupied for
    # the label horizon before another signal can be counted.
    executable_directions = directions.copy()
    if timestamps is not None and len(timestamps) == len(directions) and holding_period_minutes and holding_period_minutes > 0:
        next_available: dict[str, float] = {}
        for index, direction in enumerate(directions):
            if direction == 0:
                continue
            try:
                stamp = datetime.fromisoformat(timestamps[index].replace("Z", "+00:00")).timestamp()
            except (ValueError, TypeError):
                continue
            symbol = symbols[index] if symbols is not None and index < len(symbols) else "__portfolio__"
            if stamp < next_available.get(symbol, float("-inf")):
                executable_directions[index] = 0
            else:
                next_available[symbol] = stamp + holding_period_minutes * 60
    active = executable_directions != 0
    if returns_long is not None and returns_short is not None:
        realized_for_direction = np.where(
            executable_directions > 0,
            returns_long,
            np.where(executable_directions < 0, returns_short, 0.0),
        )
    else:
        realized_for_direction = executable_directions * realized_returns
    costs = active.astype(np.float64) * (
        transaction_costs
        if transaction_costs is not None
        else (transaction_cost_bps / 10_000)
    )
    strategy_returns = realized_for_direction - costs
    return executable_directions, active, realized_for_direction, strategy_returns


def _return_proxy_metrics(
    prefix: str,
    predictions: np.ndarray,
    realized_returns: np.ndarray,
    all_label_classes: np.ndarray,
    transaction_cost_bps: float,
    transaction_costs: np.ndarray | None = None,
    returns_long: np.ndarray | None = None,
    returns_short: np.ndarray | None = None,
    timestamps: list[str] | None = None,
    symbols: list[str] | None = None,
    holding_period_minutes: int | None = None,
) -> dict[str, float]:
    _, active, realized_for_direction, strategy_returns = _strategy_return_path(
        predictions,
        realized_returns,
        all_label_classes,
        transaction_cost_bps,
        transaction_costs,
        returns_long,
        returns_short,
        timestamps,
        symbols,
        holding_period_minutes,
    )
    equity = np.cumprod(1 + strategy_returns)
    peaks = np.maximum.accumulate(np.concatenate(([1.0], equity)))[1:]
    drawdown = np.divide(
        equity - peaks,
        peaks,
        out=np.zeros_like(equity),
        where=peaks != 0,
    )
    std = float(np.std(strategy_returns))
    sharpe_proxy = (
        float(np.mean(strategy_returns) / std * np.sqrt(len(strategy_returns)))
        if std > 0
        else 0.0
    )
    active_returns = strategy_returns[active]
    gross_profit = float(np.sum(active_returns[active_returns > 0]))
    gross_loss = float(-np.sum(active_returns[active_returns < 0]))
    profit_factor = (
        gross_profit / gross_loss
        if gross_loss > 0
        else 1_000_000.0
        if gross_profit > 0
        else 0.0
    )
    return {
        f"{prefix}_net_return_proxy": float(np.prod(1 + strategy_returns) - 1),
        f"{prefix}_mean_net_return_proxy": float(np.mean(strategy_returns)),
        f"{prefix}_max_drawdown_proxy": float(np.min(drawdown)) if len(drawdown) else 0.0,
        f"{prefix}_sharpe_proxy": sharpe_proxy,
        f"{prefix}_active_trade_count": float(np.sum(active)),
        f"{prefix}_net_expectancy_proxy": float(np.mean(active_returns))
        if len(active_returns)
        else 0.0,
        f"{prefix}_profit_factor_proxy": float(profit_factor),
        f"{prefix}_gross_profit_proxy": gross_profit,
        f"{prefix}_gross_loss_proxy": gross_loss,
        f"{prefix}_directional_hit_rate": float(
            np.mean(realized_for_direction[active] > 0)
        )
        if np.any(active)
        else 0.0,
    }


def _utc_market_session(timestamp: str) -> str:
    hour = _parse_aware_timestamp(
        timestamp,
        "PROMOTION_SCOPE_TIMESTAMP_INVALID",
    ).hour
    if hour < 7:
        return "asia_00_07_utc"
    if hour < 13:
        return "london_07_13_utc"
    if hour < 17:
        return "london_new_york_13_17_utc"
    if hour < 22:
        return "new_york_17_22_utc"
    return "rollover_22_24_utc"


def _scope_profit_factor(values: np.ndarray) -> float:
    gross_profit = float(np.sum(values[values > 0]))
    gross_loss = float(-np.sum(values[values < 0]))
    if gross_loss > 0:
        return gross_profit / gross_loss
    return 1_000_000.0 if gross_profit > 0 else 0.0


def _scope_economics(
    trace: EvaluationTrace,
    dataset: Dataset,
    settings: Settings,
    transaction_cost_bps: float,
    *,
    cost_multiplier: float,
) -> dict[str, Any]:
    """Evaluate every actively traded symbol/session on one immutable path."""

    indices = trace.sample_indices
    if (
        dataset.returns is None
        or dataset.timestamps is None
        or dataset.symbols is None
        or dataset.group_ids is not None
    ):
        return {
            "available": False,
            "reason": "SYMBOL_TIMESTAMP_RETURN_EVIDENCE_REQUIRED",
            "passed": False,
            "scopes": [],
        }
    timestamps = [dataset.timestamps[int(index)] for index in indices]
    symbols = [dataset.symbols[int(index)] for index in indices]
    costs = (
        dataset.transaction_costs[indices] * cost_multiplier
        if dataset.transaction_costs is not None
        else None
    )
    _, active, _, strategy_returns = _strategy_return_path(
        _decode(trace.predicted_encoded, dataset.label_classes),
        dataset.returns[indices],
        dataset.label_classes,
        transaction_cost_bps * cost_multiplier,
        costs,
        dataset.returns_long[indices]
        if dataset.returns_long is not None
        else None,
        dataset.returns_short[indices]
        if dataset.returns_short is not None
        else None,
        timestamps,
        symbols,
        dataset.holding_period_minutes,
    )
    sessions = [_utc_market_session(value) for value in timestamps]
    dimensions: tuple[tuple[str, list[str]], ...] = (
        ("symbol", symbols),
        ("session", sessions),
        (
            "symbol_session",
            [
                f"{symbol}|{session}"
                for symbol, session in zip(symbols, sessions, strict=True)
            ],
        ),
    )
    scope_rows: list[dict[str, Any]] = []
    for dimension, keys in dimensions:
        for key in sorted({keys[index] for index in np.flatnonzero(active)}):
            mask = active & np.asarray([value == key for value in keys])
            values = strategy_returns[mask]
            count = int(len(values))
            expectancy = float(np.mean(values)) if count else 0.0
            profit_factor = _scope_profit_factor(values)
            net_return = float(np.prod(1.0 + values) - 1.0) if count else 0.0
            passed = (
                count >= settings.model_min_scope_active_trades
                and expectancy > settings.model_min_scope_net_expectancy
                and profit_factor > settings.model_min_scope_profit_factor
                and net_return > 0.0
            )
            scope_rows.append(
                {
                    "dimension": dimension,
                    "key": key,
                    "active_trade_count": count,
                    "net_expectancy": expectancy,
                    "profit_factor": float(profit_factor),
                    "net_return": net_return,
                    "passed": passed,
                }
            )
    return {
        "available": True,
        "contract": "active-symbol-and-exclusive-utc-session-oos-v1",
        "cost_multiplier": float(cost_multiplier),
        "minimum_active_trades": settings.model_min_scope_active_trades,
        "minimum_net_expectancy_exclusive": (
            settings.model_min_scope_net_expectancy
        ),
        "minimum_profit_factor_exclusive": (
            settings.model_min_scope_profit_factor
        ),
        "active_trade_count": int(np.sum(active)),
        "scope_count": len(scope_rows),
        "failed_scope_count": sum(not row["passed"] for row in scope_rows),
        "passed": bool(scope_rows) and all(row["passed"] for row in scope_rows),
        "scopes": scope_rows,
    }


def _promotion_scope_evidence(
    traces_by_seed: dict[int, list[EvaluationTrace]],
    locked_trace: EvaluationTrace,
    dataset: Dataset,
    settings: Settings,
    transaction_cost_bps: float,
) -> tuple[dict[str, float], dict[str, Any]]:
    validation_results: list[dict[str, Any]] = []
    for seed in sorted(traces_by_seed):
        indices, predictions = _stitch_seed_oos_traces(traces_by_seed[seed])
        first = traces_by_seed[seed][0]
        evidence = _scope_economics(
            EvaluationTrace(
                sample_indices=indices,
                predicted_encoded=predictions,
                probabilities=np.empty((len(indices), 0), dtype=np.float64),
                model_classes=first.model_classes,
            ),
            dataset,
            settings,
            transaction_cost_bps,
            cost_multiplier=1.0,
        )
        validation_results.append({"seed": seed, **evidence})
    holdout = _scope_economics(
        locked_trace,
        dataset,
        settings,
        transaction_cost_bps,
        cost_multiplier=1.0,
    )
    stress = _scope_economics(
        locked_trace,
        dataset,
        settings,
        transaction_cost_bps,
        cost_multiplier=max(1.0, settings.model_stress_cost_multiplier),
    )
    validation_available = bool(validation_results) and all(
        result["available"] for result in validation_results
    )
    validation_passed = validation_available and all(
        result["passed"] for result in validation_results
    )
    available = validation_available and holdout["available"] and stress["available"]
    metrics = {
        "promotion_scope_evidence_available": float(available),
        "promotion_validation_oos_scope_passed": float(validation_passed),
        "promotion_locked_holdout_scope_passed": float(holdout["passed"]),
        "promotion_stress_scope_passed": float(stress["passed"]),
        "promotion_validation_oos_failed_scope_count": float(
            sum(result.get("failed_scope_count", 0) for result in validation_results)
        ),
        "promotion_locked_holdout_failed_scope_count": float(
            holdout.get("failed_scope_count", 0)
        ),
        "promotion_stress_failed_scope_count": float(
            stress.get("failed_scope_count", 0)
        ),
    }
    return metrics, {
        "available": available,
        "validation_oos_seed_paths": validation_results,
        "locked_holdout": holdout,
        "locked_holdout_stress": stress,
    }


def _selection_bias_evidence(
    ledger: SelectionTrialLedger | None,
    settings: Settings,
) -> tuple[dict[str, float], dict[str, Any]]:
    unavailable_metrics = {
        "selection_trial_ledger_complete": 0.0,
        "selection_pbo_available": 0.0,
        "selection_dsr_available": 0.0,
        "selection_bias_gate_passed": 0.0,
    }
    if ledger is None:
        return unavailable_metrics, {
            "available": False,
            "reason": "SELECTION_TRIAL_LEDGER_MISSING",
            "pbo": {
                "available": False,
                "reason": "PBO_REQUIRES_COMPLETE_SELECTION_MATRIX",
            },
            "deflated_sharpe_ratio": {
                "available": False,
                "reason": "DSR_REQUIRES_COMPLETE_SELECTION_TRIAL_HISTORY",
            },
        }
    trial_count = len(ledger.trial_ids)
    if trial_count < settings.model_min_selection_trial_count:
        return {
            **unavailable_metrics,
            "selection_trial_count": float(trial_count),
        }, {
            "available": False,
            "reason": "SELECTION_TRIAL_COUNT_BELOW_MINIMUM",
            "trial_count": trial_count,
        }

    in_sample = np.asarray(ledger.in_sample_scores, dtype=np.float64)
    out_of_sample = np.asarray(ledger.out_of_sample_scores, dtype=np.float64)
    relative_ranks: list[float] = []
    for trial_index in range(trial_count):
        selected_index = int(np.argmax(in_sample[:, trial_index]))
        selected_score = float(out_of_sample[selected_index, trial_index])
        column = out_of_sample[:, trial_index]
        lesser = float(np.sum(column < selected_score))
        equal = float(np.sum(column == selected_score))
        relative_ranks.append((lesser + 0.5 * equal) / len(column))
    pbo = float(np.mean(np.asarray(relative_ranks) <= 0.5))

    selected_returns = np.asarray(
        ledger.selected_candidate_returns,
        dtype=np.float64,
    )
    return_std = float(np.std(selected_returns, ddof=1))
    dsr_available = return_std > 0 and len(selected_returns) >= 20
    dsr_probability = 0.0
    observed_sharpe = 0.0
    expected_max_sharpe = 0.0
    if dsr_available:
        observed_sharpe = float(np.mean(selected_returns) / return_std)
        centered = selected_returns - float(np.mean(selected_returns))
        skewness = float(np.mean(centered**3) / (return_std**3))
        kurtosis = float(np.mean(centered**4) / (return_std**4))
        candidate_sharpes = np.asarray(
            ledger.candidate_sharpes,
            dtype=np.float64,
        )
        sharpe_std = float(np.std(candidate_sharpes, ddof=1))
        sharpe_mean = float(np.mean(candidate_sharpes))
        candidate_count = len(candidate_sharpes)
        normal = NormalDist()
        euler_gamma = 0.5772156649015329
        expected_max_sharpe = sharpe_mean + sharpe_std * (
            (1.0 - euler_gamma)
            * normal.inv_cdf(1.0 - (1.0 / candidate_count))
            + euler_gamma
            * normal.inv_cdf(1.0 - (1.0 / (candidate_count * exp(1.0))))
        )
        variance_term = (
            1.0
            - skewness * observed_sharpe
            + ((kurtosis - 1.0) / 4.0) * (observed_sharpe**2)
        )
        if variance_term > 0:
            statistic = (
                (observed_sharpe - expected_max_sharpe)
                * sqrt(len(selected_returns) - 1)
                / sqrt(variance_term)
            )
            dsr_probability = float(normal.cdf(statistic))
        else:
            dsr_available = False
    passed = (
        pbo <= settings.model_max_probability_of_backtest_overfitting
        and dsr_available
        and dsr_probability >= settings.model_min_deflated_sharpe_probability
    )
    metrics = {
        "selection_trial_ledger_complete": 1.0,
        "selection_trial_count": float(trial_count),
        "selection_candidate_count": float(len(ledger.candidate_ids)),
        "selection_pbo_available": 1.0,
        "selection_probability_of_backtest_overfitting": pbo,
        "selection_dsr_available": float(dsr_available),
        "selection_deflated_sharpe_probability": dsr_probability,
        "selection_bias_gate_passed": float(passed),
    }
    return metrics, {
        "available": True,
        "contract_version": ledger.contract_version,
        "candidate_ids": ledger.candidate_ids,
        "trial_ids": ledger.trial_ids,
        "current_candidate_id": ledger.current_candidate_id,
        "selected_candidate_id": ledger.selected_candidate_id,
        "pbo": {
            "available": True,
            "probability": pbo,
            "maximum": settings.model_max_probability_of_backtest_overfitting,
            "relative_oos_ranks": relative_ranks,
        },
        "deflated_sharpe_ratio": {
            "available": dsr_available,
            "probability": dsr_probability if dsr_available else None,
            "minimum_probability": settings.model_min_deflated_sharpe_probability,
            "observed_sharpe": observed_sharpe,
            "expected_maximum_selected_sharpe": expected_max_sharpe,
            "observation_count": len(selected_returns),
            "reason": None if dsr_available else "DSR_VARIANCE_UNAVAILABLE",
        },
        "passed": passed,
    }


def _nested_selection_trial_ledger(
    records: list[dict[str, Any]],
    selected_candidate_returns: np.ndarray,
    *,
    algorithm: str,
) -> tuple[SelectionTrialLedger | None, dict[str, Any]]:
    """Build honest pre-holdout selection evidence from nested WF trials.

    Each temporal fold is one independent calibration->validation trial.  The
    current calibrated model competes with two candidates fixed before the
    validation outcome is seen: a causal trend baseline and no-trade.  Seed
    replicas are reduced by the median inside a fold; they are never counted
    as additional trials.  The locked holdout is deliberately absent.
    """

    required = (
        "selection_model_calibration_net_return_proxy",
        "selection_baseline_calibration_net_return_proxy",
        "validation_net_return_proxy",
        "baseline_trend_validation_net_return_proxy",
        "validation_sharpe_proxy",
        "baseline_trend_validation_sharpe_proxy",
    )
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        try:
            fold = int(record["fold"])
            metrics = record["metrics"]
        except (KeyError, TypeError, ValueError):
            continue
        if not isinstance(metrics, dict) or any(
            not isinstance(metrics.get(name), (int, float))
            or not isfinite(float(metrics[name]))
            for name in required
        ):
            continue
        grouped[fold].append(record)
    folds = sorted(grouped)
    if len(folds) < 4:
        return None, {
            "available": False,
            "reason": "NESTED_SELECTION_REQUIRES_FOUR_COMPLETE_FOLDS",
            "complete_fold_count": len(folds),
            "locked_holdout_used": False,
        }

    def fold_median(fold: int, name: str) -> float:
        return float(np.median([
            float(record["metrics"][name]) for record in grouped[fold]
        ]))

    model_in = [fold_median(fold, required[0]) for fold in folds]
    trend_in = [fold_median(fold, required[1]) for fold in folds]
    flat = [0.0 for _ in folds]
    model_out = [fold_median(fold, required[2]) for fold in folds]
    trend_out = [fold_median(fold, required[3]) for fold in folds]
    candidate_ids = [
        f"{algorithm}_nested_calibrated_model_v1",
        "causal_trend_baseline_v1",
        "no_trade_baseline_v1",
    ]
    aggregate_in_sample = [
        float(np.median(model_in)),
        float(np.median(trend_in)),
        0.0,
    ]
    selected_index = int(np.argmax(np.asarray(aggregate_in_sample)))
    if selected_index != 0:
        return None, {
            "available": False,
            "reason": "CURRENT_MODEL_NOT_SELECTED_IN_NESTED_CALIBRATION",
            "candidate_ids": candidate_ids,
            "selected_candidate_id": candidate_ids[selected_index],
            "aggregate_in_sample_scores": aggregate_in_sample,
            "trial_count": len(folds),
            "locked_holdout_used": False,
        }
    returns = np.asarray(selected_candidate_returns, dtype=np.float64).reshape(-1)
    returns = returns[np.isfinite(returns)]
    if len(returns) < 20:
        return None, {
            "available": False,
            "reason": "NESTED_SELECTION_ACTIVE_RETURNS_BELOW_DSR_MINIMUM",
            "active_return_count": len(returns),
            "trial_count": len(folds),
            "locked_holdout_used": False,
        }
    ledger = SelectionTrialLedger(
        contract_version="selection-trial-ledger-v1",
        candidate_ids=candidate_ids,
        trial_ids=[
            f"walk_forward_fold_{fold}_calibration_to_validation"
            for fold in folds
        ],
        current_candidate_id=candidate_ids[0],
        selected_candidate_id=candidate_ids[0],
        in_sample_scores=[model_in, trend_in, flat],
        out_of_sample_scores=[model_out, trend_out, flat],
        candidate_sharpes=[
            float(np.median([
                fold_median(fold, required[4]) for fold in folds
            ])),
            float(np.median([
                fold_median(fold, required[5]) for fold in folds
            ])),
            0.0,
        ],
        selected_candidate_returns=returns.tolist(),
    )
    return ledger, {
        "available": True,
        "contract_version": "nested-calibration-selection-trials-v1",
        "source": "trainer_nested_calibration_and_validation_only",
        "seed_replicas_count_as_trials": False,
        "trial_count": len(folds),
        "active_return_count": len(returns),
        "locked_holdout_used": False,
    }


def _active_strategy_returns_for_trace(
    trace: EvaluationTrace,
    dataset: Dataset,
    transaction_cost_bps: float,
) -> np.ndarray:
    if dataset.returns is None or dataset.group_ids is not None:
        return np.asarray([], dtype=np.float64)
    indices = trace.sample_indices
    timestamps = (
        [dataset.timestamps[int(index)] for index in indices]
        if dataset.timestamps is not None
        else None
    )
    symbols = (
        [dataset.symbols[int(index)] for index in indices]
        if dataset.symbols is not None
        else None
    )
    _, active, _, strategy_returns = _strategy_return_path(
        _decode(trace.predicted_encoded, dataset.label_classes),
        dataset.returns[indices],
        dataset.label_classes,
        transaction_cost_bps,
        dataset.transaction_costs[indices]
        if dataset.transaction_costs is not None
        else None,
        dataset.returns_long[indices]
        if dataset.returns_long is not None
        else None,
        dataset.returns_short[indices]
        if dataset.returns_short is not None
        else None,
        timestamps,
        symbols,
        dataset.holding_period_minutes,
    )
    return strategy_returns[active]


def _feature_ablation_telemetry(
    model: Any,
    dataset: Dataset,
    training: slice,
    evaluation: slice,
    decision_threshold: float,
    stability: dict[str, Any],
    *,
    maximum_features: int = 12,
) -> dict[str, Any]:
    if not stability.get("available"):
        return {
            "available": False,
            "reason": "FEATURE_STABILITY_REQUIRED_BEFORE_ABLATION",
        }
    selected_names = [
        row["name"]
        for row in stability.get("features", [])[:maximum_features]
        if row.get("name") in dataset.feature_names
    ]
    if not selected_names:
        return {"available": False, "reason": "NO_STABLE_FEATURES_TO_ABLATE"}
    evaluation_features = np.asarray(dataset.features[evaluation]).copy()
    training_features = np.asarray(dataset.features[training])
    baseline_probabilities = np.asarray(
        model.predict_proba(evaluation_features),
        dtype=np.float64,
    )
    model_classes = np.asarray(model.classes_, dtype=np.int64)
    baseline_predictions = _thresholded_predictions(
        baseline_probabilities,
        model_classes,
        dataset.label_classes,
        decision_threshold,
    )
    base_feature_count = len(dataset.feature_names)
    sequence_length = (
        int(dataset.input_contract["sequence_length"])
        if isinstance(dataset.input_contract, dict)
        and dataset.input_contract.get("kind") == "causal_sequence"
        else 1
    )
    if evaluation_features.shape[1] != base_feature_count * sequence_length:
        return {
            "available": False,
            "reason": "FEATURE_ABLATION_LAYOUT_UNSUPPORTED",
        }
    results: list[dict[str, Any]] = []
    for feature_name in selected_names:
        base_index = dataset.feature_names.index(feature_name)
        columns = [
            step * base_feature_count + base_index
            for step in range(sequence_length)
        ]
        ablated = evaluation_features.copy()
        for column in columns:
            ablated[:, column] = float(np.median(training_features[:, column]))
        probabilities = np.asarray(model.predict_proba(ablated), dtype=np.float64)
        predictions = _thresholded_predictions(
            probabilities,
            model_classes,
            dataset.label_classes,
            decision_threshold,
        )
        results.append(
            {
                "feature": feature_name,
                "prediction_change_rate": float(
                    np.mean(predictions != baseline_predictions)
                ),
                "mean_probability_l1_shift": float(
                    np.mean(np.sum(np.abs(probabilities - baseline_probabilities), axis=1))
                ),
            }
        )
    return {
        "available": bool(results),
        "contract": "locked-holdout-median-perturbation-report-only-v1",
        "used_for_feature_selection": False,
        "execution_weight_application": "none",
        "evaluated_feature_count": len(results),
        "features": results,
    }


def _select_decision_threshold(
    model: Any,
    dataset: Dataset,
    split: slice,
    settings: Settings,
    transaction_cost_bps: float,
) -> tuple[float, dict[str, float]]:
    if dataset.group_ids is not None:
        if dataset.returns is None:
            raise ValueError("EXIT_POLICY_RETURNS_REQUIRED")
        features = dataset.features[split]
        probabilities = np.asarray(model.predict_proba(features), dtype=np.float64)
        model_classes = np.asarray(model.classes_, dtype=np.int64)
        group_ids = dataset.group_ids[split]
        thresholds = np.linspace(.50, .90, 9)
        minimum_actions = min(
            10,
            max(2, len(set(group_ids)) // 4),
        )
        best_threshold = .50
        best_score: tuple[float, float, float, float] | None = None
        valid_candidates = 0
        for threshold in thresholds:
            encoded = _exit_thresholded_predictions(
                probabilities,
                model_classes,
                dataset.label_classes,
                float(threshold),
            )
            replay = _exit_policy_replay_metrics(
                "candidate",
                _decode(encoded, dataset.label_classes),
                dataset.returns[split],
                group_ids,
                dataset.transaction_costs[split]
                if dataset.transaction_costs is not None
                else None,
            )
            if replay["candidate_exit_action_count"] < minimum_actions:
                continue
            valid_candidates += 1
            score = (
                replay["candidate_exit_mean_improvement_r"],
                replay["candidate_exit_mean_acted_improvement_r"],
                -replay["candidate_exit_harmful_action_rate"],
                float(threshold),
            )
            if best_score is None or score > best_score:
                best_score = score
                best_threshold = float(threshold)
        return best_threshold, {
            "threshold_search_candidates": float(len(thresholds)),
            "threshold_search_valid_candidates": float(valid_candidates),
            "threshold_search_min_active_trades": float(minimum_actions),
        }
    if dataset.returns is None or 0 not in dataset.label_classes:
        return 0.0, {
            "threshold_search_candidates": 1.0,
            "threshold_search_min_active_trades": 0.0,
        }

    features = dataset.features[split]
    probabilities = np.asarray(model.predict_proba(features), dtype=np.float64)
    model_classes = np.asarray(model.classes_, dtype=np.int64)
    # Threshold calibration and the final quality gate have different sample
    # units. The former operates on one fold while the latter uses the full
    # stitched OOS path. In addition, the evaluator suppresses overlapping M1
    # entries until the label horizon expires. Requiring the bundle-wide
    # minimum inside every fold made 15m/30m calibration mathematically
    # impossible and silently fell back to threshold zero (usually all-flat).
    # Measure the fold's executable capacity using the same occupancy contract,
    # adapt only when the configured minimum is infeasible, and keep the
    # independent OOS/holdout quality minima unchanged.
    feasible_active = len(features)
    if (
        dataset.timestamps is not None
        and len(dataset.timestamps) == len(dataset.features)
        and dataset.holding_period_minutes
        and dataset.holding_period_minutes > 0
    ):
        start, stop, step = split.indices(len(dataset.features))
        if step != 1:
            raise ValueError("THRESHOLD_CALIBRATION_SLICE_STEP_MUST_BE_ONE")
        next_available: dict[str, float] = {}
        feasible_active = 0
        for absolute_index in range(start, stop):
            try:
                stamp = datetime.fromisoformat(
                    dataset.timestamps[absolute_index].replace("Z", "+00:00")
                ).timestamp()
            except (ValueError, TypeError):
                continue
            symbol = (
                dataset.symbols[absolute_index]
                if dataset.symbols is not None
                and absolute_index < len(dataset.symbols)
                else "__portfolio__"
            )
            if stamp < next_available.get(symbol, float("-inf")):
                continue
            feasible_active += 1
            next_available[symbol] = (
                stamp + dataset.holding_period_minutes * 60
            )
    feasible_active = max(1, min(len(features), feasible_active))
    configured_minimum = max(1, settings.model_min_validation_active_trades)
    capacity_adjusted = configured_minimum > feasible_active
    minimum_active = (
        max(
            1,
            int(
                np.ceil(
                    feasible_active
                    * settings.model_threshold_min_feasible_trade_fraction
                )
            ),
        )
        if capacity_adjusted
        else configured_minimum
    )
    maximum_active = min(
        feasible_active,
        max(
            minimum_active,
            int(
                np.floor(
                    len(features)
                    * settings.model_max_validation_active_trade_rate
                )
            ),
        ),
    )
    # Candidate cut points are ranked on raw rows, whereas the acceptance band
    # is measured after overlapping entries are suppressed. Scale the raw rank
    # targets by the observed occupancy ratio so the search visits the actual
    # executable band instead of looking only at too-sparse score cutoffs.
    occupancy_ratio = len(features) / feasible_active
    raw_minimum_active = min(
        len(features),
        max(1, int(np.ceil(minimum_active * occupancy_ratio))),
    )
    raw_maximum_active = min(
        len(features),
        max(raw_minimum_active, int(np.ceil(maximum_active * occupancy_ratio))),
    )
    thresholds = _signed_threshold_candidates(
        probabilities,
        model_classes,
        dataset.label_classes,
        settings,
        raw_minimum_active,
        raw_maximum_active,
    )
    best_threshold = 0.0
    best_score: tuple[float, float, float, float, float] | None = None
    selected_active = 0.0
    valid_candidates = 0
    for threshold in thresholds:
        predicted_encoded = _thresholded_predictions(
            probabilities,
            model_classes,
            dataset.label_classes,
            float(threshold),
        )
        proxy = _return_proxy_metrics(
            "candidate",
            _decode(predicted_encoded, dataset.label_classes),
            dataset.returns[split],
            dataset.label_classes,
            transaction_cost_bps,
            dataset.transaction_costs[split]
            if dataset.transaction_costs is not None
            else None,
            dataset.returns_long[split] if dataset.returns_long is not None else None,
            dataset.returns_short[split] if dataset.returns_short is not None else None,
            dataset.timestamps[split] if dataset.timestamps is not None else None,
            dataset.symbols[split] if dataset.symbols is not None else None,
            dataset.holding_period_minutes,
        )
        active = proxy["candidate_active_trade_count"]
        if active < minimum_active or active > maximum_active:
            continue
        valid_candidates += 1
        score = (
            proxy["candidate_net_return_proxy"],
            proxy["candidate_sharpe_proxy"],
            proxy["candidate_max_drawdown_proxy"],
            -float(active),
            float(threshold),
        )
        if best_score is None or score > best_score:
            best_score = score
            best_threshold = float(threshold)
            selected_active = float(active)
    return best_threshold, {
        "threshold_search_candidates": float(len(thresholds)),
        "threshold_search_valid_candidates": float(valid_candidates),
        "threshold_search_min_active_trades": float(minimum_active),
        "threshold_search_max_active_trades": float(maximum_active),
        "threshold_search_selected_active_trades": selected_active,
        "threshold_search_feasible_active_trades": float(feasible_active),
        "threshold_search_configured_min_active_trades": float(
            configured_minimum
        ),
        "threshold_search_capacity_adjusted": float(capacity_adjusted),
        "threshold_search_raw_min_active_rows": float(raw_minimum_active),
        "threshold_search_raw_max_active_rows": float(raw_maximum_active),
        "threshold_search_min_signed_margin": float(
            settings.model_decision_threshold_min
        ),
        "threshold_search_max_signed_margin": float(
            settings.model_decision_threshold_max
        ),
    }


def _trend_following_baseline(
    dataset: Dataset,
    split: slice,
    prefix: str,
    transaction_cost_bps: float,
) -> dict[str, float]:
    """Fixed, non-optimized trend/momentum benchmark.

    The rule requires agreement between a medium EMA trend and medium-horizon momentum,
    trades only in the detected trend regime, and avoids unusually large
    spread-to-ATR observations. It is a benchmark, never an execution policy.
    """
    # Sequence tensors are flattened time-major for the estimator. The fixed
    # benchmark must read the final (decision-time) state rather than the
    # oldest state in the lookback window.
    feature_offset = (
        dataset.features.shape[1] - len(dataset.feature_names)
        if (
            dataset.input_contract is not None
            and dataset.input_contract.get("kind") == "causal_sequence"
        )
        else 0
    )
    indices = {
        name: feature_offset + index
        for index, name in enumerate(dataset.feature_names)
    }
    # Unified state names are intentionally timeframe-qualified. Keep the
    # benchmark fixed, but map it to the M5 setup and M15 regime features so
    # the baseline gate cannot silently disable itself.
    if {"m5_atr_pct", "m5_ema_spread_atr", "m5_return_12", "m5_spread_pct", "m5_valid_history", "m15_trend_direction", "m15_valid_history"}.issubset(indices):
        atr_name, ema_name, momentum_name, spread_name, valid_m5_name, trend_name, valid_m15_name = (
            "m5_atr_pct", "m5_ema_spread_atr", "m5_return_12", "m5_spread_pct", "m5_valid_history", "m15_trend_direction", "m15_valid_history"
        )
        unified = True
    else:
        required = {"atr_pct", "ema_spread_atr", "ema_fast_slope_4_atr", "log_return_16", "spread_atr", "regime_trend"}
        if dataset.returns is None or not required.issubset(indices):
            return {f"{prefix}_available": 0.0}
        atr_name, ema_name, momentum_name, spread_name, valid_m5_name, trend_name, valid_m15_name = (
            "atr_pct", "ema_spread_atr", "log_return_16", "spread_atr", None, "regime_trend", None
        )
        unified = False
    if dataset.returns is None:
        return {f"{prefix}_available": 0.0}

    features = dataset.features[split]
    atr_pct = np.maximum(np.abs(features[:, indices[atr_name]]), 1e-9)
    ema_spread = features[:, indices[ema_name]]
    if unified:
        if dataset.timestamps is None or dataset.symbols is None:
            return {f"{prefix}_available": 0.0}
        by_symbol: dict[str, tuple[list[float], list[float]]] = {}
        for row_index, (timestamp, symbol) in enumerate(
            zip(dataset.timestamps, dataset.symbols, strict=True)
        ):
            parsed = _parse_aware_timestamp(
                timestamp,
                "INVALID_BASELINE_TIMESTAMP",
            ).timestamp()
            key = str(symbol).strip().upper()
            times, values = by_symbol.setdefault(key, ([], []))
            times.append(parsed)
            values.append(float(dataset.features[row_index, indices[ema_name]]))
        absolute_indices = np.arange(len(dataset.features))[split]
        ema_slope_values: list[float] = []
        for absolute_index in absolute_indices:
            timestamp = _parse_aware_timestamp(
                dataset.timestamps[int(absolute_index)],
                "INVALID_BASELINE_TIMESTAMP",
            ).timestamp()
            key = str(dataset.symbols[int(absolute_index)]).strip().upper()
            times, values = by_symbol[key]
            prior_index = bisect_right(times, timestamp - (20 * 60)) - 1
            current = float(dataset.features[int(absolute_index), indices[ema_name]])
            ema_slope_values.append(
                current - values[prior_index] if prior_index >= 0 else 0.0
            )
        ema_slope = np.asarray(ema_slope_values, dtype=np.float64)
    else:
        ema_slope = features[:, indices["ema_fast_slope_4_atr"]]
    momentum_units = features[:, indices[momentum_name]] / atr_pct
    spread_atr = features[:, indices[spread_name]]
    trend_regime = features[:, indices[trend_name]] >= 0.5 if not unified else np.abs(features[:, indices[trend_name]]) > 0
    valid_history = (features[:, indices[valid_m5_name]] >= 0.5) if valid_m5_name else True
    valid_regime = (features[:, indices[valid_m15_name]] >= 0.5) if valid_m15_name else True

    ema_direction = np.sign(ema_spread)
    momentum_direction = np.sign(momentum_units)
    slope_aligned = np.sign(ema_slope) == ema_direction
    active = (
        valid_history
        & valid_regime
        & trend_regime
        & slope_aligned
        & (ema_direction == momentum_direction)
        & (np.abs(ema_spread) >= 0.10)
        & (np.abs(momentum_units) >= 0.75)
        & (spread_atr <= (0.001 if unified else 0.25))
    )
    predictions = np.where(active, ema_direction, 0.0)
    metrics = _return_proxy_metrics(
        prefix,
        predictions,
        dataset.returns[split],
        dataset.label_classes,
        transaction_cost_bps,
        dataset.transaction_costs[split]
        if dataset.transaction_costs is not None
        else None,
        dataset.returns_long[split] if dataset.returns_long is not None else None,
        dataset.returns_short[split] if dataset.returns_short is not None else None,
        dataset.timestamps[split] if dataset.timestamps is not None else None,
        dataset.symbols[split] if dataset.symbols is not None else None,
        dataset.holding_period_minutes,
    )
    metrics[f"{prefix}_available"] = 1.0
    return metrics


def _evaluation_trace(
    model: Any,
    dataset: Dataset,
    split: slice,
    decision_threshold: float,
) -> EvaluationTrace:
    features = dataset.features[split]
    probabilities = np.asarray(model.predict_proba(features), dtype=np.float64)
    model_classes = np.asarray(model.classes_, dtype=np.int64)
    predicted_encoded = (
        _exit_thresholded_predictions(
            probabilities,
            model_classes,
            dataset.label_classes,
            decision_threshold,
        )
        if dataset.group_ids is not None
        else _thresholded_predictions(
            probabilities,
            model_classes,
            dataset.label_classes,
            decision_threshold,
        )
    )
    start, stop, step = split.indices(len(dataset.features))
    if step != 1:
        raise ValueError("EVALUATION_SLICE_STEP_MUST_BE_ONE")
    return EvaluationTrace(
        sample_indices=np.arange(start, stop, dtype=np.int64),
        predicted_encoded=predicted_encoded,
        probabilities=probabilities,
        model_classes=model_classes,
    )


def _evaluate_trace(
    dataset: Dataset,
    trace: EvaluationTrace,
    prefix: str,
    transaction_cost_bps: float,
) -> dict[str, float]:
    indices = trace.sample_indices
    metrics = _classification_metrics(
        prefix,
        dataset.encoded_labels[indices],
        trace.predicted_encoded,
        trace.probabilities,
        trace.model_classes,
        dataset.evaluation_sample_weights[indices]
        if dataset.evaluation_sample_weights is not None
        else dataset.sample_weights[indices]
        if dataset.sample_weights is not None
        else None,
        int(np.flatnonzero(dataset.label_classes == 0)[0])
        if np.any(dataset.label_classes == 0)
        else None,
    )
    if dataset.returns is not None:
        timestamps = (
            [dataset.timestamps[int(index)] for index in indices]
            if dataset.timestamps is not None
            else None
        )
        symbols = (
            [dataset.symbols[int(index)] for index in indices]
            if dataset.symbols is not None
            else None
        )
        if dataset.group_ids is not None:
            metrics.update(
                _exit_policy_replay_metrics(
                    prefix,
                    _decode(trace.predicted_encoded, dataset.label_classes),
                    dataset.returns[indices],
                    [dataset.group_ids[int(index)] for index in indices],
                    dataset.transaction_costs[indices]
                    if dataset.transaction_costs is not None
                    else None,
                )
            )
        else:
            metrics.update(_return_proxy_metrics(
                prefix,
                _decode(trace.predicted_encoded, dataset.label_classes),
                dataset.returns[indices],
                dataset.label_classes,
                transaction_cost_bps,
                dataset.transaction_costs[indices]
                if dataset.transaction_costs is not None
                else None,
                dataset.returns_long[indices]
                if dataset.returns_long is not None
                else None,
                dataset.returns_short[indices]
                if dataset.returns_short is not None
                else None,
                timestamps,
                symbols,
                dataset.holding_period_minutes,
            ))
    return metrics


def _temporal_reasoning_outcome(
    dataset: Dataset,
    trace: EvaluationTrace,
    transaction_cost_bps: float,
) -> tuple[np.ndarray, str]:
    """Return a per-row OOS outcome for diagnostic feature reasoning.

    Primary trading models use the frozen fold policy's realized net return,
    including per-row costs and the one-position-per-symbol overlap guard.
    Non-return tasks retain their decoded label as an explicitly different
    diagnostic target. Neither path is used to fit or select that fold model.
    """

    indices = trace.sample_indices
    if dataset.returns is None or dataset.group_ids is not None:
        return (
            _decode(dataset.encoded_labels[indices], dataset.label_classes),
            "oos_decoded_label",
        )
    timestamps = (
        [dataset.timestamps[int(index)] for index in indices]
        if dataset.timestamps is not None
        else None
    )
    symbols = (
        [dataset.symbols[int(index)] for index in indices]
        if dataset.symbols is not None
        else None
    )
    _, _, _, strategy_returns = _strategy_return_path(
        _decode(trace.predicted_encoded, dataset.label_classes),
        dataset.returns[indices],
        dataset.label_classes,
        transaction_cost_bps,
        dataset.transaction_costs[indices]
        if dataset.transaction_costs is not None
        else None,
        dataset.returns_long[indices]
        if dataset.returns_long is not None
        else None,
        dataset.returns_short[indices]
        if dataset.returns_short is not None
        else None,
        timestamps,
        symbols,
        dataset.holding_period_minutes,
    )
    return strategy_returns, "frozen_policy_oos_net_return_after_cost"


def _evaluate(
    model: Any,
    dataset: Dataset,
    split: slice,
    prefix: str,
    transaction_cost_bps: float,
    decision_threshold: float,
) -> dict[str, float]:
    return _evaluate_trace(
        dataset,
        _evaluation_trace(model, dataset, split, decision_threshold),
        prefix,
        transaction_cost_bps,
    )


def _evaluate_fast_profit_auxiliary(
    model: Any,
    dataset: Dataset,
    split: slice,
    prefix: str,
) -> dict[str, float]:
    """Score auxiliary heads without affecting the directional quality gate."""

    unavailable = {f"{prefix}_fast_profit_0p5r_available": 0.0}
    if dataset.auxiliary_targets is None or not hasattr(
        model,
        "predict_auxiliary",
    ):
        return unavailable
    prediction = model.predict_auxiliary(dataset.features[split])
    targets = _take_auxiliary_targets(dataset.auxiliary_targets, split)
    if targets is None:
        return unavailable
    weights = (
        dataset.evaluation_sample_weights[split]
        if dataset.evaluation_sample_weights is not None
        else None
    )

    def average(values: np.ndarray) -> float:
        return float(np.average(values, weights=weights))

    metrics: dict[str, float] = dict(unavailable)
    bars_to_1r = targets["fast_profit_bars_to_1r"].astype(np.int64)
    activity = (bars_to_1r > 0).astype(np.int8)
    probability = np.asarray(
        prediction["tradeability_probability"],
        dtype=np.float64,
    )
    metrics[f"{prefix}_tradeability_brier"] = average(
        np.square(probability - activity)
    )
    metrics[f"{prefix}_tradeability_average_precision"] = float(
        average_precision_score(activity, probability, sample_weight=weights)
    )
    if len(np.unique(activity)) == 2:
        metrics[f"{prefix}_tradeability_roc_auc"] = float(
            roc_auc_score(activity, probability, sample_weight=weights)
        )
    metrics[f"{prefix}_tradeability_balanced_accuracy"] = float(
        balanced_accuracy_score(
            activity,
            (probability >= 0.5).astype(np.int8),
            sample_weight=weights,
        )
    )
    half_r = targets.get("fast_profit_bars_to_0p5r")
    if (
        dataset.fast_profit_auxiliary_contract_version
        == "fast-profit-multitask-sequence-v2"
        and half_r is not None
    ):
        metrics[f"{prefix}_fast_profit_0p5r_available"] = 1.0
        half_r = np.asarray(half_r, dtype=np.int64)
        predicted_active = (probability >= 0.5).astype(np.int8)
        for horizon in (3, 5):
            arrived = ((half_r > 0) & (half_r <= horizon)).astype(np.int8)
            metric_prefix = f"{prefix}_fast_profit_0p5r_within_{horizon}_bars"
            metrics[f"{metric_prefix}_positive_count"] = float(
                np.sum(arrived)
            )
            metrics[f"{metric_prefix}_positive_rate"] = float(
                np.average(arrived, weights=weights)
            )
            metrics[f"{metric_prefix}_brier"] = average(
                np.square(probability - arrived)
            )
            metrics[f"{metric_prefix}_precision"] = float(
                precision_score(
                    arrived,
                    predicted_active,
                    zero_division=0,
                    sample_weight=weights,
                )
            )
            metrics[f"{metric_prefix}_recall"] = float(
                recall_score(
                    arrived,
                    predicted_active,
                    zero_division=0,
                    sample_weight=weights,
                )
            )
            if len(np.unique(arrived)) == 2:
                metrics[f"{metric_prefix}_pr_auc"] = float(
                    average_precision_score(
                        arrived,
                        probability,
                        sample_weight=weights,
                    )
                )
                metrics[f"{metric_prefix}_classification_available"] = 1.0
            else:
                metrics[f"{metric_prefix}_pr_auc"] = 0.0
                metrics[f"{metric_prefix}_classification_available"] = 0.0
    true_direction = targets["fast_profit_direction"].astype(np.int8)
    predicted_direction = np.asarray(
        prediction["predicted_fast_direction"],
        dtype=np.int8,
    )
    metrics[f"{prefix}_direction_balanced_accuracy"] = float(
        balanced_accuracy_score(
            true_direction,
            predicted_direction,
            sample_weight=weights,
        )
    )
    predicted_arrival = np.asarray(
        prediction["predicted_bars_to_1r"],
        dtype=np.int8,
    )
    metrics[f"{prefix}_first_arrival_balanced_accuracy"] = float(
        balanced_accuracy_score(
            bars_to_1r,
            predicted_arrival,
            sample_weight=weights,
        )
    )
    expected_bars = np.asarray(
        prediction["expected_bars_to_1r"],
        dtype=np.float64,
    )
    censored_bars = np.where(bars_to_1r == 0, 6, bars_to_1r)
    metrics[f"{prefix}_expected_bars_mae"] = average(
        np.abs(expected_bars - censored_bars)
    )
    cdf = np.asarray(prediction["target_cdf_1r"], dtype=np.float64)
    for bar in range(1, 6):
        arrived = ((bars_to_1r > 0) & (bars_to_1r <= bar)).astype(np.int8)
        metrics[f"{prefix}_cdf_bar_{bar}_brier"] = average(
            np.square(cdf[:, bar - 1] - arrived)
        )
    for target_name, output_name in (
        ("max_favorable_move_r", "mfe_r"),
        ("max_adverse_move_r", "mae_r"),
    ):
        if target_name not in targets or output_name not in prediction:
            continue
        metrics[f"{prefix}_{output_name}_mae"] = average(
            np.abs(
                np.asarray(prediction[output_name], dtype=np.float64)
                - targets[target_name]
            )
        )
    return metrics


def _evaluate_stressed_costs(
    model: Any,
    dataset: Dataset,
    split: slice,
    transaction_cost_bps: float,
    decision_threshold: float,
    cost_multiplier: float,
    prefix: str = "stress_test",
) -> dict[str, float]:
    """Evaluate the frozen decision rule under worse execution friction."""
    if dataset.returns is None:
        return {f"{prefix}_available": 0.0}
    probabilities = np.asarray(model.predict_proba(dataset.features[split]), dtype=np.float64)
    model_classes = np.asarray(model.classes_, dtype=np.int64)
    predicted_encoded = (
        _exit_thresholded_predictions(
            probabilities,
            model_classes,
            dataset.label_classes,
            decision_threshold,
        )
        if dataset.group_ids is not None
        else _thresholded_predictions(
            probabilities,
            model_classes,
            dataset.label_classes,
            decision_threshold,
        )
    )
    if dataset.group_ids is not None and "execution_cost_r" in dataset.feature_names:
        # Exit returns are already net relative to the actually realized
        # baseline. Stress only the uncertain *additional* early-exit
        # friction; subtracting the full cost again would double count it.
        execution_cost_column = dataset.feature_names.index("execution_cost_r")
        stressed_costs = np.maximum(
            0.0,
            dataset.features[split, execution_cost_column],
        ) * max(0.0, cost_multiplier - 1.0)
    else:
        stressed_costs = (
            dataset.transaction_costs[split] * cost_multiplier
            if dataset.transaction_costs is not None
            else None
        )
    if dataset.group_ids is not None:
        metrics = _exit_policy_replay_metrics(
            prefix,
            _decode(predicted_encoded, dataset.label_classes),
            dataset.returns[split],
            dataset.group_ids[split],
            stressed_costs,
        )
    else:
        metrics = _return_proxy_metrics(
            prefix,
            _decode(predicted_encoded, dataset.label_classes),
            dataset.returns[split],
            dataset.label_classes,
            transaction_cost_bps * cost_multiplier,
            stressed_costs,
            dataset.returns_long[split] if dataset.returns_long is not None else None,
            dataset.returns_short[split] if dataset.returns_short is not None else None,
            dataset.timestamps[split] if dataset.timestamps is not None else None,
            dataset.symbols[split] if dataset.symbols is not None else None,
            dataset.holding_period_minutes,
        )
    metrics[f"{prefix}_available"] = 1.0
    metrics[f"{prefix}_cost_multiplier"] = float(cost_multiplier)
    return metrics


def _quality_gate(
    metrics: dict[str, float],
    dataset: Dataset,
    settings: Settings,
    model_type: str | None = None,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    minimum_walk_forward_folds = (
        settings.model_sequence_min_walk_forward_folds
        if (
            isinstance(dataset.input_contract, dict)
            and dataset.input_contract.get("kind") == "causal_sequence"
        )
        else settings.model_walk_forward_folds
    )
    stitched_validation = (
        metrics.get("walk_forward_leakage_guard_passed", 0.0) >= 1.0
    )

    if is_symbol_scoped_unified_model(model_type):
        # These are estimator-local gates. A bundle-wide sample total or a
        # profitable second instrument must never compensate for an
        # under-sampled/losing estimator for this symbol.
        if dataset.training_symbol is None:
            reasons.append("PER_SYMBOL_TRAINING_SYMBOL_REQUIRED")
        if metrics.get("per_symbol_estimator_contract_passed", 0.0) < 1.0:
            reasons.append("PER_SYMBOL_ESTIMATOR_CONTRACT_REQUIRED")
        if (
            metrics.get("per_symbol_sample_count", 0.0)
            < settings.model_min_training_samples
        ):
            reasons.append("PER_SYMBOL_TRAINING_SAMPLES_BELOW_MINIMUM")
        if metrics.get("per_symbol_split_gate_passed", 0.0) < 1.0:
            reasons.append("PER_SYMBOL_SPLIT_EVIDENCE_REQUIRED")
        if metrics.get("per_symbol_horizon_contract_passed", 0.0) < 1.0:
            reasons.append("PER_SYMBOL_HORIZON_CONTRACT_REQUIRED")
    if is_primary_unified_model(model_type):
        if metrics.get("per_symbol_scope_gate_passed", 0.0) < 1.0:
            reasons.append("PER_SYMBOL_SCOPE_ECONOMICS_FAILED")

    def validation_metric(suffix: str, default: float) -> float:
        # A leakage-safe stitched OOS trace is preferred when present. Some
        # binary research classifiers expose the same purged walk-forward
        # aggregate under the older `validation_*` names, so absence of an
        # alias must not turn valid evidence into a synthetic zero.
        if stitched_validation:
            stitched_name = f"validation_oos_{suffix}"
            if stitched_name in metrics:
                return metrics[stitched_name]
        return metrics.get(f"validation_{suffix}", default)

    if settings.model_require_walk_forward:
        if metrics.get("walk_forward_leakage_guard_passed", 0.0) < 1.0:
            reasons.append("PURGED_WALK_FORWARD_REQUIRED")
        if (
            metrics.get("walk_forward_fold_count", 0.0)
            < minimum_walk_forward_folds
        ):
            reasons.append("WALK_FORWARD_FOLDS_BELOW_MINIMUM")
        if (
            metrics.get("walk_forward_seed_count", 0.0)
            < settings.model_walk_forward_min_seeds
        ):
            reasons.append("WALK_FORWARD_SEEDS_BELOW_MINIMUM")
        if metrics.get("locked_holdout_used_for_selection", 1.0) != 0.0:
            reasons.append("LOCKED_HOLDOUT_SELECTION_LEAKAGE")
    if model_type in EXIT_POLICY_MODEL_TYPES:
        if dataset.training_symbol is None:
            reasons.append("EXIT_POLICY_TRAINING_SYMBOL_REQUIRED")
        if set(dataset.symbols or []) != {dataset.training_symbol}:
            reasons.append("EXIT_POLICY_SINGLE_SYMBOL_ESTIMATOR_REQUIRED")
        if dataset.group_ids is None:
            reasons.append("EXIT_POLICY_GROUP_IDS_REQUIRED")
            return False, reasons
        if validation_metric("exit_group_count", 0.0) < 20:
            reasons.append("EXIT_POLICY_VALIDATION_POSITIONS_BELOW_MINIMUM")
        if metrics.get("test_exit_group_count", 0.0) < 20:
            reasons.append("EXIT_POLICY_HOLDOUT_POSITIONS_BELOW_MINIMUM")
        if validation_metric("exit_action_count", 0.0) < 10:
            reasons.append("EXIT_POLICY_VALIDATION_ACTIONS_BELOW_MINIMUM")
        if metrics.get("test_exit_action_count", 0.0) < 10:
            reasons.append("EXIT_POLICY_HOLDOUT_ACTIONS_BELOW_MINIMUM")
        if validation_metric("exit_mean_acted_improvement_r", 0.0) <= 0:
            reasons.append("EXIT_POLICY_VALIDATION_IMPROVEMENT_NOT_POSITIVE")
        if metrics.get("test_exit_mean_acted_improvement_r", 0.0) <= 0:
            reasons.append("EXIT_POLICY_HOLDOUT_IMPROVEMENT_NOT_POSITIVE")
        if metrics.get("stress_test_exit_mean_acted_improvement_r", 0.0) <= 0:
            reasons.append("EXIT_POLICY_STRESS_IMPROVEMENT_NOT_POSITIVE")
        if metrics.get("stress_test_2x_exit_mean_acted_improvement_r", 0.0) <= 0:
            reasons.append("EXIT_POLICY_STRESS_2X_IMPROVEMENT_NOT_POSITIVE")
        if validation_metric("exit_mean_improvement_r_lower_95", -1_000_000_000.0) <= 0:
            reasons.append("EXIT_POLICY_VALIDATION_IMPROVEMENT_CI_NOT_POSITIVE")
        if metrics.get("test_exit_mean_improvement_r_lower_95", -1_000_000_000.0) <= 0:
            reasons.append("EXIT_POLICY_HOLDOUT_IMPROVEMENT_CI_NOT_POSITIVE")
        if metrics.get("stress_test_exit_mean_improvement_r_lower_95", -1_000_000_000.0) <= 0:
            reasons.append("EXIT_POLICY_STRESS_IMPROVEMENT_CI_NOT_POSITIVE")
        if metrics.get("stress_test_2x_exit_mean_improvement_r_lower_95", -1_000_000_000.0) <= 0:
            reasons.append("EXIT_POLICY_STRESS_2X_IMPROVEMENT_CI_NOT_POSITIVE")
        if validation_metric("exit_median_acted_improvement_r", -1.0) < 0:
            reasons.append("EXIT_POLICY_VALIDATION_MEDIAN_IMPROVEMENT_NEGATIVE")
        if metrics.get("test_exit_median_acted_improvement_r", -1.0) < 0:
            reasons.append("EXIT_POLICY_HOLDOUT_MEDIAN_IMPROVEMENT_NEGATIVE")
        if validation_metric("exit_worst_decile_mean_r", -1.0) < -.25:
            reasons.append("EXIT_POLICY_VALIDATION_WORST_DECILE_TOO_LOW")
        if metrics.get("test_exit_worst_decile_mean_r", -1.0) < -.25:
            reasons.append("EXIT_POLICY_HOLDOUT_WORST_DECILE_TOO_LOW")
        if validation_metric("exit_harmful_action_rate_upper_95", 1.0) > .45:
            reasons.append("EXIT_POLICY_VALIDATION_HARMFUL_RATE_TOO_HIGH")
        if metrics.get("test_exit_harmful_action_rate_upper_95", 1.0) > .45:
            reasons.append("EXIT_POLICY_HOLDOUT_HARMFUL_RATE_TOO_HIGH")
        if validation_metric("roc_auc", 0.0) < .55:
            reasons.append("EXIT_POLICY_VALIDATION_ROC_AUC_BELOW_MINIMUM")
        if metrics.get("test_roc_auc", 0.0) < .55:
            reasons.append("EXIT_POLICY_HOLDOUT_ROC_AUC_BELOW_MINIMUM")
        return not reasons, reasons
    if model_type in RESEARCH_EVENT_MODEL_TYPES:
        reason_prefix = (
            "OPPORTUNITY"
            if model_type == "unified_opportunity_5m"
            else "IMPULSE"
        )
        validation_auc = validation_metric("roc_auc", 0.0)
        test_auc = metrics.get("test_roc_auc", 0.0)
        test_base_rate = metrics.get("test_positive_rate", 1.0)
        validation_average_precision = validation_metric(
            "average_precision",
            0.0,
        )
        test_average_precision = metrics.get("test_average_precision", 0.0)
        if validation_auc < settings.model_impulse_min_validation_roc_auc:
            reasons.append(
                f"{reason_prefix}_VALIDATION_ROC_AUC_BELOW_MINIMUM"
            )
        if test_auc < settings.model_impulse_min_test_roc_auc:
            reasons.append(f"{reason_prefix}_TEST_ROC_AUC_BELOW_MINIMUM")
        if (
            validation_average_precision
            < validation_metric("positive_rate", 1.0)
            + settings.model_impulse_min_average_precision_lift
        ):
            reasons.append(
                f"{reason_prefix}_VALIDATION_AVERAGE_PRECISION_LIFT_BELOW_MINIMUM"
            )
        if (
            test_average_precision
            < test_base_rate + settings.model_impulse_min_average_precision_lift
        ):
            reasons.append(
                f"{reason_prefix}_TEST_AVERAGE_PRECISION_LIFT_BELOW_MINIMUM"
            )
        if (
            metrics.get("test_positive_count", 0.0)
            < settings.model_impulse_min_test_positive_samples
        ):
            reasons.append(
                f"{reason_prefix}_TEST_POSITIVE_SAMPLES_BELOW_MINIMUM"
            )
        return not reasons, reasons
    if settings.model_require_return_metrics and dataset.returns is None:
        reasons.append("RETURN_METRICS_REQUIRED")
    if dataset.returns is not None:
        if (
            settings.model_require_positive_validation_return
            and validation_metric("net_return_proxy", 0.0) <= 0.0
        ):
            reasons.append("VALIDATION_NET_RETURN_NOT_POSITIVE")
        if (
            settings.model_require_positive_test_return
            and metrics.get("test_net_return_proxy", 0.0) <= 0.0
        ):
            reasons.append("TEST_NET_RETURN_NOT_POSITIVE")
        if metrics.get("test_sharpe_proxy", float("-inf")) < settings.model_min_test_sharpe:
            reasons.append("TEST_SHARPE_BELOW_MINIMUM")
        if (
            metrics.get("stress_test_net_return_proxy", float("-inf"))
            <= settings.model_min_stress_test_return
        ):
            reasons.append("STRESS_TEST_RETURN_NOT_ABOVE_MINIMUM")
        if metrics.get("test_max_drawdown_proxy", -1.0) < -abs(
            settings.model_max_test_drawdown
        ):
            reasons.append("TEST_DRAWDOWN_ABOVE_MAXIMUM")
        if (
            validation_metric("active_trade_count", 0.0)
            < settings.model_min_validation_active_trades
        ):
            reasons.append("VALIDATION_ACTIVE_TRADES_BELOW_MINIMUM")
        if (
            metrics.get("test_active_trade_count", 0.0)
            < settings.model_min_test_active_trades
        ):
            reasons.append("TEST_ACTIVE_TRADES_BELOW_MINIMUM")
        baseline_active = metrics.get(
            "baseline_trend_test_active_trade_count",
            0.0,
        )
        if (
            settings.model_require_outperform_trend_baseline
            and metrics.get("baseline_trend_test_available", 0.0) < 1.0
        ):
            reasons.append("TREND_BASELINE_UNAVAILABLE")
        if (
            settings.model_require_outperform_trend_baseline
            and baseline_active >= settings.model_min_test_active_trades
            and metrics.get("test_net_return_proxy", float("-inf"))
            <= metrics.get("baseline_trend_test_net_return_proxy", float("-inf"))
        ):
            reasons.append("TEST_RETURN_DID_NOT_BEAT_TREND_BASELINE")
    if (
        is_primary_unified_model(model_type)
        and settings.model_require_hard_promotion_evidence
    ):
        if metrics.get("promotion_scope_evidence_available", 0.0) < 1.0:
            reasons.append("PROMOTION_SCOPE_EVIDENCE_REQUIRED")
        if metrics.get("promotion_validation_oos_scope_passed", 0.0) < 1.0:
            reasons.append("PROMOTION_VALIDATION_SCOPE_ECONOMICS_FAILED")
        if metrics.get("promotion_locked_holdout_scope_passed", 0.0) < 1.0:
            reasons.append("PROMOTION_LOCKED_HOLDOUT_SCOPE_ECONOMICS_FAILED")
        if metrics.get("promotion_stress_scope_passed", 0.0) < 1.0:
            reasons.append("PROMOTION_STRESS_SCOPE_ECONOMICS_FAILED")
        if metrics.get("selection_trial_ledger_complete", 0.0) < 1.0:
            reasons.append("SELECTION_TRIAL_LEDGER_REQUIRED")
        if metrics.get("selection_pbo_available", 0.0) < 1.0:
            reasons.append("PBO_EVIDENCE_REQUIRED")
        if metrics.get("selection_dsr_available", 0.0) < 1.0:
            reasons.append("DEFLATED_SHARPE_EVIDENCE_REQUIRED")
        if metrics.get("selection_bias_gate_passed", 0.0) < 1.0:
            reasons.append("SELECTION_BIAS_GATE_FAILED")
        if metrics.get("feature_stability_evidence_available", 0.0) < 1.0:
            reasons.append("FEATURE_STABILITY_EVIDENCE_REQUIRED")
        if (
            metrics.get("feature_stability_record_count", 0.0)
            < settings.model_min_feature_stability_records
        ):
            reasons.append("FEATURE_STABILITY_RECORDS_BELOW_MINIMUM")
    if (
        settings.model_min_test_balanced_accuracy > 0
        and metrics.get("test_balanced_accuracy", 0.0)
        < settings.model_min_test_balanced_accuracy
    ):
        reasons.append("TEST_BALANCED_ACCURACY_BELOW_MINIMUM")
    test_auc = metrics.get(
        "test_roc_auc_ovr_macro",
        metrics.get("test_roc_auc", 0.0),
    )
    if test_auc < settings.model_min_test_roc_auc:
        reasons.append("TEST_ROC_AUC_BELOW_MINIMUM")
    if (
        validation_metric("directional_hit_rate", 0.0)
        < settings.model_min_validation_directional_hit_rate
    ):
        reasons.append("VALIDATION_DIRECTIONAL_HIT_RATE_BELOW_MINIMUM")
    if (
        metrics.get("test_directional_hit_rate", 0.0)
        < settings.model_min_test_directional_hit_rate
    ):
        reasons.append("TEST_DIRECTIONAL_HIT_RATE_BELOW_MINIMUM")
    return not reasons, reasons


def _timestamp_at(values: list[str] | None, index: int) -> str | None:
    if not values:
        return None
    return values[max(0, min(len(values) - 1, index))]


def _window_metadata(
    window: IndexWindow,
    timestamps: list[str] | None,
) -> dict[str, int | str | None]:
    return {
        "start_index": window.start,
        "end_index_exclusive": window.stop,
        "sample_count": window.sample_count,
        "start_timestamp": _timestamp_at(timestamps, window.start),
        "end_timestamp": _timestamp_at(timestamps, window.stop - 1),
    }


def _window_fingerprint(dataset: Dataset, window: IndexWindow) -> str:
    digest = sha256()
    digest.update(
        np.ascontiguousarray(dataset.features[window.as_slice()]).tobytes()
    )
    digest.update(
        np.ascontiguousarray(dataset.labels[window.as_slice()]).tobytes()
    )
    if dataset.timestamps is not None:
        digest.update(
            "\x1f".join(dataset.timestamps[window.as_slice()]).encode("utf-8")
        )
    if dataset.symbols is not None:
        digest.update(
            "\x1f".join(dataset.symbols[window.as_slice()]).encode("utf-8")
        )
    if dataset.group_ids is not None:
        digest.update(
            "\x1f".join(dataset.group_ids[window.as_slice()]).encode("utf-8")
        )
    if dataset.sample_weights is not None:
        digest.update(
            np.ascontiguousarray(
                dataset.sample_weights[window.as_slice()]
            ).tobytes()
        )
    if dataset.evaluation_sample_weights is not None:
        digest.update(
            np.ascontiguousarray(
                dataset.evaluation_sample_weights[window.as_slice()]
            ).tobytes()
        )
    if dataset.auxiliary_targets is not None:
        for name in sorted(dataset.auxiliary_targets):
            digest.update(name.encode("ascii"))
            digest.update(
                np.ascontiguousarray(
                    dataset.auxiliary_targets[name][window.as_slice()]
                ).tobytes()
            )
    return digest.hexdigest()


def _resolved_walk_forward_seeds(
    request: TrainRequest,
    settings: Settings,
) -> list[int]:
    if request.walk_forward_seeds is not None:
        seeds = list(request.walk_forward_seeds)
    else:
        desired = max(1, settings.model_walk_forward_min_seeds)
        # Large coprime offsets make accidental adjacent-RNG correlation less
        # likely while keeping the primary artifact seed first.
        offsets = (0, 104_729, 209_759, 314_693, 419_659, 524_699, 629_701, 734_711)
        seeds = [
            (request.seed + offsets[index]) % 2_147_483_648
            for index in range(min(desired, len(offsets)))
        ]
    if any(seed < 0 or seed > 2_147_483_647 for seed in seeds):
        raise ValueError("WALK_FORWARD_SEED_OUT_OF_RANGE")
    if len(set(seeds)) != len(seeds):
        raise ValueError("WALK_FORWARD_SEEDS_MUST_BE_UNIQUE")
    return seeds


def _numeric_summary(values: list[float]) -> dict[str, float]:
    finite = np.asarray([value for value in values if np.isfinite(value)], dtype=np.float64)
    if not len(finite):
        # Preserve the training response contract and let the centralized
        # sanitizer/quality gate record NON_FINITE_EVALUATION_METRICS. A
        # sparse chronological fold must produce a rejected artifact with
        # lineage, never an HTTP 422 that erases the evaluation evidence.
        missing = float("nan")
        return {
            "median": missing,
            "iqr": missing,
            "worst": missing,
            "best": missing,
        }
    return {
        "median": float(np.median(finite)),
        "iqr": float(np.percentile(finite, 75) - np.percentile(finite, 25)),
        "worst": float(np.min(finite)),
        "best": float(np.max(finite)),
    }


def _aggregate_walk_forward_metrics(
    records: list[dict[str, Any]],
) -> dict[str, float]:
    if not records:
        raise ValueError("WALK_FORWARD_EVALUATION_MISSING")
    metric_names = sorted(
        set.intersection(
            *[
                set(record["metrics"].keys())
                for record in records
            ]
        )
    )
    output: dict[str, float] = {}
    for name in metric_names:
        values = [float(record["metrics"][name]) for record in records]
        summary = _numeric_summary(values)
        # Keep fold/seed diagnostics under walk_forward_*. Route-dependent
        # validation_* values are replaced below by stitched OOS metrics.
        output[name] = summary["median"]
        stable_name = (
            name[len("validation_") :]
            if name.startswith("validation_")
            else name
        )
        for statistic, value in summary.items():
            output[f"walk_forward_{stable_name}_{statistic}"] = value
    return output


def _grouped_metric_results(
    records: list[dict[str, Any]],
    group_key: str,
    metric_names: tuple[str, ...],
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    groups = sorted({int(record[group_key]) for record in records})
    for group in groups:
        group_records = [
            record for record in records if int(record[group_key]) == group
        ]
        output.append(
            {
                group_key: group,
                "evaluation_count": len(group_records),
                "metrics": {
                    metric_name: float(
                        np.median(
                            [
                                float(record["metrics"][metric_name])
                                for record in group_records
                                if metric_name in record["metrics"]
                            ]
                        )
                    )
                    for metric_name in metric_names
                    if any(
                        metric_name in record["metrics"]
                        for record in group_records
                    )
                },
            }
        )
    return output


def _stitch_seed_oos_traces(
    traces: list[EvaluationTrace],
) -> tuple[np.ndarray, np.ndarray]:
    trace = _stitched_seed_oos_trace(traces)
    return trace.sample_indices, trace.predicted_encoded


def _stitched_seed_oos_trace(
    traces: list[EvaluationTrace],
) -> EvaluationTrace:
    if not traces:
        raise ValueError("WALK_FORWARD_OOS_TRACE_MISSING")
    for trace in traces:
        sample_count = len(trace.sample_indices)
        if (
            len(trace.predicted_encoded) != sample_count
            or len(trace.probabilities) != sample_count
        ):
            raise ValueError("WALK_FORWARD_OOS_TRACE_LENGTH_MISMATCH")

    indices = np.concatenate([trace.sample_indices for trace in traces])
    predictions = np.concatenate(
        [trace.predicted_encoded for trace in traces]
    )
    probabilities = np.concatenate([trace.probabilities for trace in traces])
    model_classes = traces[0].model_classes
    if any(
        not np.array_equal(trace.model_classes, model_classes)
        for trace in traces[1:]
    ):
        raise ValueError("WALK_FORWARD_OOS_MODEL_CLASS_MISMATCH")
    if len(np.unique(indices)) != len(indices):
        raise ValueError("WALK_FORWARD_OOS_INDEX_OVERLAP")
    order = np.argsort(indices, kind="stable")
    return EvaluationTrace(
        sample_indices=indices[order],
        predicted_encoded=predictions[order],
        probabilities=probabilities[order],
        model_classes=model_classes,
    )


def _stitched_oos_validation_metrics(
    traces_by_seed: dict[int, list[EvaluationTrace]],
    dataset: Dataset,
    transaction_cost_bps: float,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Score each seed on one unique chronological OOS path.

    Fold validation windows are disjoint evidence. They are stitched once per
    seed before return, drawdown, Sharpe, trade-count and hit-rate metrics are
    calculated. Seed paths are robustness replicates over the same market
    observations, so their sample/trade counts are summarized by the median
    and are never added together.
    """

    if not traces_by_seed:
        raise ValueError("WALK_FORWARD_OOS_TRACE_MISSING")

    expected_indices: np.ndarray | None = None
    seed_results: list[dict[str, Any]] = []
    for seed in sorted(traces_by_seed):
        stitched_trace = _stitched_seed_oos_trace(traces_by_seed[seed])
        indices = stitched_trace.sample_indices
        predicted_encoded = stitched_trace.predicted_encoded
        if expected_indices is None:
            expected_indices = indices
        elif not np.array_equal(expected_indices, indices):
            raise ValueError("WALK_FORWARD_OOS_SEED_COVERAGE_MISMATCH")

        route_metrics: dict[str, float] = {}
        if dataset.returns is not None:
            timestamps = (
                [dataset.timestamps[int(index)] for index in indices]
                if dataset.timestamps is not None
                else None
            )
            symbols = (
                [dataset.symbols[int(index)] for index in indices]
                if dataset.symbols is not None
                else None
            )
            if dataset.group_ids is not None:
                route_metrics = _exit_policy_replay_metrics(
                    "validation_oos",
                    _decode(predicted_encoded, dataset.label_classes),
                    dataset.returns[indices],
                    [dataset.group_ids[int(index)] for index in indices],
                    dataset.transaction_costs[indices]
                    if dataset.transaction_costs is not None
                    else None,
                )
            else:
                route_metrics = _return_proxy_metrics(
                    "validation_oos",
                    _decode(predicted_encoded, dataset.label_classes),
                    dataset.returns[indices],
                    dataset.label_classes,
                    transaction_cost_bps,
                    dataset.transaction_costs[indices]
                    if dataset.transaction_costs is not None
                    else None,
                    dataset.returns_long[indices]
                    if dataset.returns_long is not None
                    else None,
                    dataset.returns_short[indices]
                    if dataset.returns_short is not None
                    else None,
                    timestamps,
                    symbols,
                    dataset.holding_period_minutes,
                )
        per_symbol_metrics: dict[str, dict[str, float]] = {}
        if dataset.symbols is not None:
            normalized_symbols = np.asarray(
                [str(value).strip().upper() for value in dataset.symbols],
                dtype=object,
            )
            for symbol in sorted(set(normalized_symbols[indices].tolist())):
                selected = normalized_symbols[indices] == symbol
                symbol_trace = EvaluationTrace(
                    sample_indices=indices[selected],
                    predicted_encoded=stitched_trace.predicted_encoded[selected],
                    probabilities=stitched_trace.probabilities[selected],
                    model_classes=stitched_trace.model_classes,
                )
                symbol_values = _evaluate_trace(
                    dataset,
                    symbol_trace,
                    "validation_oos",
                    transaction_cost_bps,
                )
                per_symbol_metrics[str(symbol)] = {
                    name.removeprefix("validation_oos_"): float(value)
                    for name, value in symbol_values.items()
                }
        seed_results.append(
            {
                "seed": seed,
                "sample_count": len(indices),
                "fold_trace_count": len(traces_by_seed[seed]),
                "metrics": route_metrics,
                "per_symbol_metrics": per_symbol_metrics,
            }
        )

    assert expected_indices is not None
    metrics: dict[str, float] = {
        "validation_oos_unique_samples": float(len(expected_indices)),
        "validation_oos_seed_count": float(len(seed_results)),
        "validation_oos_return_metrics_available": float(
            dataset.returns is not None
        ),
        "validation_oos_overlap_guard_passed": 1.0,
        "validation_oos_seed_coverage_guard_passed": 1.0,
        "validation_oos_symbol_count": float(len(set(dataset.symbols or []))),
        "validation_oos_symbol_metrics_available": float(
            dataset.symbols is not None
        ),
    }
    if dataset.returns is None:
        return metrics, seed_results

    metric_names = sorted(
        set.intersection(
            *[
                set(result["metrics"].keys())
                for result in seed_results
            ]
        )
    )
    for metric_name in metric_names:
        summary = _numeric_summary(
            [
                float(result["metrics"][metric_name])
                for result in seed_results
            ]
        )
        # The public validation_oos_* value is the robust seed aggregate.
        # Seed paths share the exact OOS observations, so summing them would
        # manufacture evidence and inflate active-trade counts.
        metrics[metric_name] = summary["median"]
        for statistic, value in summary.items():
            metrics[f"{metric_name}_seed_{statistic}"] = value

        # Preserve the established quality-gate/API names, but change their
        # semantics from a median fold result to the stitched OOS seed median.
        suffix = metric_name.removeprefix("validation_oos_")
        metrics[f"validation_{suffix}"] = summary["median"]
    return metrics, seed_results


def _walk_forward_group_timestamps(dataset: Dataset) -> list[str]:
    if dataset.timestamps is None:
        raise ValueError("WALK_FORWARD_TIMESTAMPS_REQUIRED")
    if dataset.input_contract is not None:
        cadence_seconds = int(dataset.input_contract["cadence_seconds"])
    elif dataset.group_ids is not None:
        # Exit-policy labels become available at irregular position-close
        # instants. Grouping raw millisecond timestamps would make a five-group
        # purge much shorter than the declared five-minute label horizon.
        cadence_seconds = 60
    else:
        return list(dataset.timestamps)
    grouped: list[str] = []
    for value in dataset.timestamps:
        timestamp = _parse_aware_timestamp(value, "INVALID_SEQUENCE_TIMESTAMP")
        epoch_seconds = int(timestamp.timestamp())
        bucket_seconds = (epoch_seconds // cadence_seconds) * cadence_seconds
        grouped.append(
            datetime.fromtimestamp(
                bucket_seconds,
                tz=timezone.utc,
            ).isoformat().replace("+00:00", "Z")
        )
    return grouped


def _minimum_label_complete_training_groups(
    grouped_timestamps: list[str],
    encoded_labels: np.ndarray,
    expected_classes: np.ndarray,
) -> int:
    """Return the first chronological timestamp prefix containing all classes.

    This is a fit-admissibility boundary, not model selection.  It scans only
    the expanding training prefix and never moves a validation or locked
    holdout observation into training.  Equal-time observations remain one
    indivisible group, so a cross-symbol timestamp cannot straddle the chosen
    boundary.
    """

    if len(grouped_timestamps) != len(encoded_labels):
        raise ValueError("WALK_FORWARD_LABEL_TIMESTAMP_LENGTH_MISMATCH")
    required = {int(value) for value in expected_classes.tolist()}
    observed: set[int] = set()
    groups = 0
    previous: str | None = None
    for timestamp, label in zip(
        grouped_timestamps,
        encoded_labels,
        strict=True,
    ):
        if timestamp != previous:
            groups += 1
            previous = timestamp
        observed.add(int(label))
        if observed == required:
            return max(2, groups)
    raise ValueError("DATASET_MISSING_LABEL_CLASS")


def _assert_grouped_episode_contract(
    dataset: Dataset,
    plan: WalkForwardPlan | None = None,
) -> None:
    if dataset.group_ids is None:
        return
    if dataset.timestamps is None:
        raise ValueError("GROUPED_POLICY_TIMESTAMPS_REQUIRED")
    locations: dict[str, list[int]] = {}
    for index, group in enumerate(dataset.group_ids):
        locations.setdefault(group, []).append(index)
    for group, indices in locations.items():
        if indices != list(range(indices[0], indices[-1] + 1)):
            raise ValueError("GROUPED_POLICY_EPISODE_NOT_CONTIGUOUS")
        if len({dataset.timestamps[index] for index in indices}) != 1:
            raise ValueError("GROUPED_POLICY_LABEL_AVAILABILITY_MISMATCH")
        if dataset.state_timestamps is None:
            raise ValueError("EXIT_POLICY_STATE_TIMESTAMPS_REQUIRED")
        state_times = [
            _parse_aware_timestamp(
                dataset.state_timestamps[index],
                "INVALID_STATE_TIMESTAMP",
            )
            for index in indices
        ]
        if state_times != sorted(state_times):
            raise ValueError("GROUPED_POLICY_STATE_TIME_NOT_MONOTONIC")
    if plan is None:
        return

    def groups(window: IndexWindow) -> set[str]:
        return set(dataset.group_ids[window.start:window.stop])

    for fold in plan.folds:
        train = groups(fold.train)
        calibration = groups(fold.calibration)
        validation = groups(fold.validation)
        if train & calibration or train & validation or calibration & validation:
            raise ValueError("GROUPED_POLICY_FOLD_EPISODE_OVERLAP")
    if groups(plan.final_training) & groups(plan.locked_holdout):
        raise ValueError("GROUPED_POLICY_HOLDOUT_EPISODE_OVERLAP")


def _assert_grouped_policy_time_separation(
    dataset: Dataset,
    plan: WalkForwardPlan,
) -> None:
    """Verify the purge in elapsed time, not only irregular close groups."""

    if dataset.group_ids is None or dataset.holding_period_minutes is None:
        return
    if dataset.timestamps is None:
        raise ValueError("GROUPED_POLICY_TIMESTAMPS_REQUIRED")
    required_seconds = int(dataset.holding_period_minutes) * 60
    boundaries: list[tuple[IndexWindow, IndexWindow]] = []
    for fold in plan.folds:
        boundaries.extend(
            (
                (fold.train, fold.calibration),
                (fold.calibration, fold.validation),
            )
        )
    boundaries.append((plan.final_training, plan.locked_holdout))
    for left, right in boundaries:
        left_end = _parse_aware_timestamp(
            dataset.timestamps[left.stop - 1],
            "INVALID_GROUPED_POLICY_TIMESTAMP",
        )
        right_start = _parse_aware_timestamp(
            dataset.timestamps[right.start],
            "INVALID_GROUPED_POLICY_TIMESTAMP",
        )
        if (right_start - left_end).total_seconds() < required_seconds:
            raise ValueError("GROUPED_POLICY_SPLIT_TIME_SEPARATION_INSUFFICIENT")


def _assert_sequence_plan_time_separation(
    dataset: Dataset,
    plan: WalkForwardPlan,
) -> None:
    if dataset.input_contract is None:
        return
    if dataset.timestamps is None:
        raise ValueError("WALK_FORWARD_TIMESTAMPS_REQUIRED")
    required_seconds = (
        int(dataset.input_contract["required_purge_bars"])
        * int(dataset.input_contract["cadence_seconds"])
    )
    boundaries: list[tuple[IndexWindow, IndexWindow]] = []
    for fold in plan.folds:
        boundaries.extend(
            (
                (fold.train, fold.calibration),
                (fold.calibration, fold.validation),
            )
        )
    boundaries.append((plan.final_training, plan.locked_holdout))
    for left, right in boundaries:
        left_end = _parse_aware_timestamp(
            dataset.timestamps[left.stop - 1],
            "INVALID_SEQUENCE_TIMESTAMP",
        )
        right_start = _parse_aware_timestamp(
            dataset.timestamps[right.start],
            "INVALID_SEQUENCE_TIMESTAMP",
        )
        if (right_start - left_end).total_seconds() < required_seconds:
            raise ValueError("SEQUENCE_SPLIT_TIME_SEPARATION_INSUFFICIENT")


def _effective_embargo_groups(
    request: TrainRequest,
    dataset: Dataset,
    settings: Settings,
) -> int:
    requested = (
        request.embargo_bars
        if request.embargo_bars is not None
        else settings.model_embargo_bars
    )
    sequence_required_gap = (
        int(dataset.input_contract["required_purge_bars"])
        if dataset.input_contract is not None
        else 0
    )
    # Tabular labels also look into the future. A short default embargo lets a
    # calibration label overlap validation even when the purge before
    # calibration is correct. Unified rows are minute-grouped, so the declared
    # holding horizon is the minimum safe number of timestamp groups.
    label_horizon_groups = int(dataset.holding_period_minutes or 0)
    return max(requested, sequence_required_gap, label_horizon_groups)


def _walk_forward_training(
    request: TrainRequest,
    dataset: Dataset,
    settings: Settings,
) -> (
    tuple[Any, float, dict[str, float], dict[str, Any], dict[str, Any]]
    | WalkForwardChunkPending
):
    if dataset.timestamps is None:
        raise ValueError("WALK_FORWARD_TIMESTAMPS_REQUIRED")
    if request.purge_bars is not None:
        purge_groups = request.purge_bars
    elif request.purge_gap_samples is not None:
        group_sizes: list[int] = []
        group_start = 0
        for index in range(1, len(dataset.timestamps) + 1):
            if (
                index == len(dataset.timestamps)
                or dataset.timestamps[index] != dataset.timestamps[index - 1]
            ):
                group_sizes.append(index - group_start)
                group_start = index
        typical_group_size = max(1.0, float(np.median(group_sizes)))
        purge_groups = max(
            1,
            int(ceil(request.purge_gap_samples / typical_group_size)),
        )
    else:
        purge_groups = max(1, settings.model_purge_gap_samples)
    if (
        dataset.holding_period_minutes is not None
        and purge_groups < dataset.holding_period_minutes
    ):
        raise ValueError("PURGE_SHORTER_THAN_LABEL_HORIZON")
    fold_count = (
        request.walk_forward_folds
        if request.walk_forward_folds is not None
        else settings.model_walk_forward_folds
    )
    if fold_count < 1 or fold_count > 10:
        raise ValueError("WALK_FORWARD_FOLD_COUNT_OUT_OF_RANGE")
    effective_embargo_groups = _effective_embargo_groups(
        request,
        dataset,
        settings,
    )
    grouped_timestamps = _walk_forward_group_timestamps(dataset)
    expected_classes = np.arange(len(dataset.label_classes))
    minimum_initial_train_groups = _minimum_label_complete_training_groups(
        grouped_timestamps,
        dataset.encoded_labels,
        expected_classes,
    )
    plan = build_walk_forward_plan(
        grouped_timestamps,
        fold_count=fold_count,
        holdout_fraction=(
            request.locked_holdout_fraction
            if request.locked_holdout_fraction is not None
            else settings.model_test_split
        ),
        purge_groups=purge_groups,
        embargo_groups=effective_embargo_groups,
        window_mode=request.walk_forward_window,
        rolling_train_groups=request.rolling_train_bars,
        minimum_initial_train_groups=minimum_initial_train_groups,
    )
    _assert_grouped_episode_contract(dataset, plan)
    _assert_grouped_policy_time_separation(dataset, plan)
    _assert_sequence_plan_time_separation(dataset, plan)
    seeds = _resolved_walk_forward_seeds(request, settings)
    dataset_fingerprint = _walk_forward_dataset_fingerprint(dataset)
    configuration_fingerprint = _walk_forward_configuration_fingerprint(
        request,
        settings,
    )
    split_fingerprint = _walk_forward_split_fingerprint(plan, seeds)
    chunk_state = (
        _load_walk_forward_chunk_checkpoint(
            request,
            dataset,
            settings,
            plan,
            seeds,
            dataset_fingerprint=dataset_fingerprint,
            configuration_fingerprint=configuration_fingerprint,
            split_fingerprint=split_fingerprint,
        )
        if request.walk_forward_chunk_size is not None
        else None
    )
    records: list[dict[str, Any]] = (
        list(chunk_state["records"]) if chunk_state is not None else []
    )
    feature_importance_records: list[dict[str, Any]] = (
        list(chunk_state["feature_importance_records"])
        if chunk_state is not None
        else []
    )
    temporal_reasoning_records: list[dict[str, Any]] = (
        list(chunk_state["temporal_reasoning_records"])
        if chunk_state is not None
        else []
    )
    thresholds: list[float] = (
        list(chunk_state["thresholds"]) if chunk_state is not None else []
    )
    oos_traces_by_seed: dict[int, list[EvaluationTrace]] = (
        {
            seed: list(chunk_state["oos_traces_by_seed"][seed])
            for seed in seeds
        }
        if chunk_state is not None
        else {seed: [] for seed in seeds}
    )

    from .training_progress import update_training_progress

    total_evaluations = len(plan.folds) * len(seeds) + 1
    completed_evaluations = len(records)
    evaluations_this_request = 0
    if request.walk_forward_chunk_size is not None:
        requested_index = request.walk_forward_chunk_index
        if requested_index is None:
            raise ValueError("WALK_FORWARD_CHUNK_CONFIG_INCOMPLETE")
        disposition = _walk_forward_chunk_cursor_disposition(
            requested_index,
            completed_evaluations,
        )
        if disposition == "replay":
            # Idempotent replay after a response/socket loss: report the
            # already durable boundary without fitting the next unit.
            update_training_progress(
                stage="chunk_checkpoint_replayed",
                totalEvaluations=total_evaluations,
                totalFolds=len(plan.folds),
                totalSeeds=len(seeds),
                completedEvaluations=completed_evaluations,
                percent=round(
                    completed_evaluations / total_evaluations * 100,
                    2,
                ),
            )
            return WalkForwardChunkPending(
                completed_evaluations=completed_evaluations,
                total_evaluations=total_evaluations,
                next_stage=(
                    "final_fit"
                    if completed_evaluations == len(plan.folds) * len(seeds)
                    else "walk_forward_fit"
                ),
                dataset_fingerprint=dataset_fingerprint,
                configuration_fingerprint=configuration_fingerprint,
                split_fingerprint=split_fingerprint,
            )
    update_training_progress(
        stage="walk_forward",
        totalEvaluations=total_evaluations,
        totalFolds=len(plan.folds),
        totalSeeds=len(seeds),
        completedEvaluations=completed_evaluations,
        percent=max(
            1.0,
            round(completed_evaluations / total_evaluations * 100, 2),
        ),
    )
    for fold_index, fold in enumerate(plan.folds):
        training_classes = np.unique(
            dataset.encoded_labels[fold.train.as_slice()]
        )
        if not np.array_equal(training_classes, expected_classes):
            raise ValueError("WALK_FORWARD_TRAINING_SPLIT_MISSING_LABEL_CLASS")
        for seed_index, seed in enumerate(seeds):
            if (fold.index, seed) in {
                (record["fold"], record["seed"])
                for record in records
            }:
                continue
            fold_model = build_model(
                request.algorithm,
                len(dataset.label_classes),
                seed,
                settings,
                dataset.input_contract,
            )
            epochs = int(getattr(fold_model, "epochs", 1))
            def report_epoch(epoch: int, total_epochs: int, *,
                             _fold=fold_index, _seed=seed_index,
                             _completed=completed_evaluations) -> None:
                fraction = (epoch / max(1, total_epochs))
                update_training_progress(
                    stage="walk_forward_fit",
                    fold=_fold + 1,
                    seedIndex=_seed + 1,
                    epoch=epoch,
                    totalEpochs=total_epochs,
                    completedEvaluations=_completed,
                    percent=round(((_completed + fraction) / total_evaluations) * 100, 2),
                )
            setattr(fold_model, "training_progress_callback_", report_epoch)
            _fit_model(
                fold_model,
                dataset.features[fold.train.as_slice()],
                dataset.encoded_labels[fold.train.as_slice()],
                (
                    dataset.sample_weights[fold.train.as_slice()]
                    if dataset.sample_weights is not None
                    else None
                ),
                _take_auxiliary_targets(
                    dataset.auxiliary_targets,
                    fold.train.as_slice(),
                ),
            )
            completed_evaluations += 1
            update_training_progress(
                stage="evaluating_fold",
                completedEvaluations=completed_evaluations,
                percent=round(completed_evaluations / total_evaluations * 100, 2),
            )
            threshold, threshold_metrics = _select_decision_threshold(
                fold_model,
                dataset,
                fold.calibration.as_slice(),
                settings,
                request.transaction_cost_bps,
            )
            thresholds.append(threshold)
            selection_calibration_metrics: dict[str, float] = {}
            if dataset.returns is not None and dataset.group_ids is None:
                calibration_trace = _evaluation_trace(
                    fold_model,
                    dataset,
                    fold.calibration.as_slice(),
                    threshold,
                )
                selection_calibration_metrics.update(
                    _evaluate_trace(
                        dataset,
                        calibration_trace,
                        "selection_model_calibration",
                        request.transaction_cost_bps,
                    )
                )
                selection_calibration_metrics.update(
                    _trend_following_baseline(
                        dataset,
                        fold.calibration.as_slice(),
                        "selection_baseline_calibration",
                        request.transaction_cost_bps,
                    )
                )
            validation_trace = _evaluation_trace(
                fold_model,
                dataset,
                fold.validation.as_slice(),
                threshold,
            )
            oos_traces_by_seed[seed].append(validation_trace)
            fold_metrics = _evaluate_trace(
                dataset,
                validation_trace,
                "validation",
                request.transaction_cost_bps,
            )
            fold_metrics.update(
                _evaluate_fast_profit_auxiliary(
                    fold_model,
                    dataset,
                    fold.validation.as_slice(),
                    "validation_aux",
                )
            )
            fold_metrics.update(
                _trend_following_baseline(
                    dataset,
                    fold.validation.as_slice(),
                    "baseline_trend_validation",
                    request.transaction_cost_bps,
                )
            )
            fold_metrics.update(selection_calibration_metrics)
            feature_importance = _normalized_feature_importance(
                fold_model,
                len(dataset.feature_names),
            )
            if feature_importance is not None:
                feature_importance_records.append(
                    {
                        "fold": fold.index,
                        "seed": seed,
                        "importance": feature_importance,
                    }
                )
            temporal_outcome, temporal_outcome_kind = (
                _temporal_reasoning_outcome(
                    dataset,
                    validation_trace,
                    request.transaction_cost_bps,
                )
            )
            temporal_reasoning_records.append(
                {
                    "fold": fold.index,
                    "seed": seed,
                    "period_start": _timestamp_at(
                        dataset.timestamps,
                        fold.validation.start,
                    ),
                    "period_end": _timestamp_at(
                        dataset.timestamps,
                        fold.validation.stop - 1,
                    ),
                    "association": oos_feature_association(
                        dataset.features[fold.validation.as_slice()],
                        temporal_outcome,
                        len(dataset.feature_names),
                    ),
                    "association_kind": temporal_outcome_kind,
                    "importance": feature_importance,
                    "metrics": fold_metrics,
                }
            )
            records.append(
                {
                    "fold": fold.index,
                    "seed": seed,
                    "decision_threshold": threshold,
                    "threshold_search": threshold_metrics,
                    "metrics": fold_metrics,
                }
            )
            # Neural fold/seed estimators are disposable. Explicit collection
            # prevents native c10 tensors from accumulating across long
            # PatchTST walk-forward evaluations in the persistent API process.
            if request.algorithm in SEQUENCE_ALGORITHMS:
                del fold_model
                gc.collect()
            evaluations_this_request += 1
            if request.walk_forward_chunk_size is not None:
                _write_walk_forward_chunk_checkpoint(
                    request,
                    settings,
                    {
                        "schema_version": WALK_FORWARD_CHUNK_CONTRACT,
                        "run_id": request.run_id,
                        "algorithm": request.algorithm,
                        "model_type": request.model_type,
                        "training_symbol": dataset.training_symbol,
                        "dataset_fingerprint": dataset_fingerprint,
                        "configuration_fingerprint": configuration_fingerprint,
                        "split_fingerprint": split_fingerprint,
                        "seeds": seeds,
                        "completed_evaluations": completed_evaluations,
                        "records": records,
                        "feature_importance_records": (
                            feature_importance_records
                        ),
                        "temporal_reasoning_records": (
                            temporal_reasoning_records
                        ),
                        "thresholds": thresholds,
                        "oos_traces_by_seed": oos_traces_by_seed,
                    },
                )
                if evaluations_this_request >= request.walk_forward_chunk_size:
                    update_training_progress(
                        stage="chunk_checkpointed",
                        completedEvaluations=completed_evaluations,
                        percent=round(
                            completed_evaluations / total_evaluations * 100,
                            2,
                        ),
                    )
                    return WalkForwardChunkPending(
                        completed_evaluations=completed_evaluations,
                        total_evaluations=total_evaluations,
                        next_stage=(
                            "final_fit"
                            if completed_evaluations == len(plan.folds) * len(seeds)
                            else "walk_forward_fit"
                        ),
                        dataset_fingerprint=dataset_fingerprint,
                        configuration_fingerprint=configuration_fingerprint,
                        split_fingerprint=split_fingerprint,
                    )

    decision_threshold = float(np.median(np.asarray(thresholds, dtype=np.float64)))
    metrics = _aggregate_walk_forward_metrics(records)
    stitched_oos_metrics, stitched_oos_seed_results = (
        _stitched_oos_validation_metrics(
            oos_traces_by_seed,
            dataset,
            request.transaction_cost_bps,
        )
    )
    metrics.update(stitched_oos_metrics)
    threshold_metric_names = sorted(
        set.intersection(
            *[
                set(record["threshold_search"].keys())
                for record in records
            ]
        )
    )
    for metric_name in threshold_metric_names:
        metrics[metric_name] = float(
            np.median(
                [
                    float(record["threshold_search"][metric_name])
                    for record in records
                ]
            )
        )
    stability_metric_names = (
        (
            "validation_net_return_proxy",
            "validation_sharpe_proxy",
            "validation_max_drawdown_proxy",
        )
        if dataset.returns is not None
        else ()
    ) + ("validation_balanced_accuracy",)
    seed_results = _grouped_metric_results(
        records,
        "seed",
        stability_metric_names,
    )
    fold_results = _grouped_metric_results(
        records,
        "fold",
        stability_metric_names,
    )
    for metric_name in stability_metric_names:
        short_name = metric_name.removeprefix("validation_")
        seed_summary = _numeric_summary(
            [
                float(result["metrics"][metric_name])
                for result in seed_results
                if metric_name in result["metrics"]
            ]
        )
        fold_summary = _numeric_summary(
            [
                float(result["metrics"][metric_name])
                for result in fold_results
                if metric_name in result["metrics"]
            ]
        )
        for statistic, value in seed_summary.items():
            metrics[
                f"walk_forward_seed_{short_name}_{statistic}"
            ] = value
        for statistic, value in fold_summary.items():
            metrics[
                f"walk_forward_fold_{short_name}_{statistic}"
            ] = value
    metrics.update(
        {
            "samples": float(len(dataset.features)),
            "train_samples": float(plan.final_training.sample_count),
            "development_samples": float(plan.development.sample_count),
            "validation_samples": float(
                sum(fold.validation.sample_count for fold in plan.folds)
            ),
            "test_samples": float(plan.locked_holdout.sample_count),
            "purge_gap_samples": float(plan.purge_groups),
            "embargo_gap_samples": float(plan.embargo_groups),
            "class_count": float(len(dataset.label_classes)),
            "decision_threshold": decision_threshold,
            "walk_forward_fold_count": float(len(plan.folds)),
            "walk_forward_seed_count": float(len(seeds)),
            "walk_forward_evaluation_count": float(len(records)),
            "walk_forward_leakage_guard_passed": 1.0,
            "locked_holdout_used_for_selection": 0.0,
        }
    )

    development_classes = np.unique(
        dataset.encoded_labels[plan.final_training.as_slice()]
    )
    if not np.array_equal(development_classes, expected_classes):
        raise ValueError("DEVELOPMENT_SPLIT_MISSING_LABEL_CLASS")
    final_model = build_model(
        request.algorithm,
        len(dataset.label_classes),
        request.seed,
        settings,
        dataset.input_contract,
    )
    final_epochs = int(getattr(final_model, "epochs", 1))
    def report_final_epoch(epoch: int, total_epochs: int) -> None:
        update_training_progress(
            stage="final_fit",
            fold=None,
            seedIndex=None,
            epoch=epoch,
            totalEpochs=total_epochs,
            completedEvaluations=completed_evaluations,
            percent=round(
                ((completed_evaluations + epoch / max(1, total_epochs))
                 / total_evaluations) * 100,
                2,
            ),
        )
    setattr(final_model, "training_progress_callback_", report_final_epoch)
    _fit_model(
        final_model,
        dataset.features[plan.final_training.as_slice()],
        dataset.encoded_labels[plan.final_training.as_slice()],
        (
            dataset.sample_weights[plan.final_training.as_slice()]
            if dataset.sample_weights is not None
            else None
        ),
        _take_auxiliary_targets(
            dataset.auxiliary_targets,
            plan.final_training.as_slice(),
        ),
    )
    # Runtime-only callback must never become part of the portable artifact.
    if hasattr(final_model, "training_progress_callback_"):
        delattr(final_model, "training_progress_callback_")
    completed_evaluations += 1
    update_training_progress(
        stage="locked_holdout_evaluation",
        epoch=final_epochs,
        completedEvaluations=completed_evaluations,
        percent=99.5,
    )
    metrics.update(
        _evaluate(
            final_model,
            dataset,
            plan.locked_holdout.as_slice(),
            "test",
            request.transaction_cost_bps,
            decision_threshold,
        )
    )
    metrics.update(
        _evaluate_fast_profit_auxiliary(
            final_model,
            dataset,
            plan.locked_holdout.as_slice(),
            "test_aux",
        )
    )
    metrics.update(
        _evaluate_stressed_costs(
            final_model,
            dataset,
            plan.locked_holdout.as_slice(),
            request.transaction_cost_bps,
            decision_threshold,
            max(1.0, settings.model_stress_cost_multiplier),
        )
    )
    if dataset.group_ids is not None:
        metrics.update(
            _evaluate_stressed_costs(
                final_model,
                dataset,
                plan.locked_holdout.as_slice(),
                request.transaction_cost_bps,
                decision_threshold,
                2.0,
                "stress_test_2x",
            )
        )
    metrics.update(
        _trend_following_baseline(
            dataset,
            plan.locked_holdout.as_slice(),
            "baseline_trend_test",
            request.transaction_cost_bps,
        )
    )

    feature_stability_records, feature_stability_kind = (
        _feature_stability_evidence_records(
            feature_importance_records,
            temporal_reasoning_records,
        )
    )
    feature_stability = _feature_selection_stability(
        feature_stability_records,
        dataset.feature_names,
    )
    feature_stability["importance_kind"] = feature_stability_kind
    temporal_reasoning = temporal_feature_reasoning(
        temporal_reasoning_records,
        dataset.feature_names,
        algorithm=request.algorithm,
        training_symbol=dataset.training_symbol,
        horizon_minutes=dataset.holding_period_minutes,
    )
    locked_trace = _evaluation_trace(
        final_model,
        dataset,
        plan.locked_holdout.as_slice(),
        decision_threshold,
    )
    promotion_scope_metrics, promotion_scope_evidence = (
        _promotion_scope_evidence(
            oos_traces_by_seed,
            locked_trace,
            dataset,
            settings,
            request.transaction_cost_bps,
        )
    )
    selection_ledger = request.selection_trial_ledger
    selection_provenance: dict[str, Any] = {
        "source": "caller_persisted_pre_request_ledger",
        "locked_holdout_used": False,
    }
    if selection_ledger is None and is_primary_unified_model(request.model_type):
        seed = sorted(oos_traces_by_seed)[0]
        selected_returns = _active_strategy_returns_for_trace(
            _stitched_seed_oos_trace(oos_traces_by_seed[seed]),
            dataset,
            request.transaction_cost_bps,
        )
        selection_ledger, selection_provenance = (
            _nested_selection_trial_ledger(
                records,
                selected_returns,
                algorithm=request.algorithm,
            )
        )
    selection_bias_metrics, selection_bias_evidence = _selection_bias_evidence(
        selection_ledger,
        settings,
    )
    selection_bias_evidence["provenance"] = selection_provenance
    if selection_ledger is None:
        trial_count = selection_provenance.get("trial_count")
        active_return_count = selection_provenance.get("active_return_count")
        if isinstance(trial_count, int):
            selection_bias_metrics["selection_trial_count"] = float(trial_count)
        if isinstance(active_return_count, int):
            selection_bias_metrics["selection_active_return_count"] = float(
                active_return_count
            )
    feature_ablation = _feature_ablation_telemetry(
        final_model,
        dataset,
        plan.final_training.as_slice(),
        plan.locked_holdout.as_slice(),
        decision_threshold,
        feature_stability,
    )
    metrics.update(promotion_scope_metrics)
    metrics.update(selection_bias_metrics)
    metrics.update(
        {
            "feature_stability_evidence_available": float(
                feature_stability.get("available") is True
            ),
            "feature_stability_record_count": float(
                feature_stability.get("record_count", 0)
            ),
            "feature_ablation_telemetry_available": float(
                feature_ablation.get("available") is True
            ),
            "feature_ablation_evaluated_count": float(
                feature_ablation.get("evaluated_feature_count", 0)
            ),
            "temporal_feature_reasoning_available": float(
                temporal_reasoning.get("available") is True
            ),
            "temporal_feature_reasoning_period_count": float(
                temporal_reasoning.get("coverage", {}).get(
                    "independent_period_count",
                    0,
                )
            ),
        }
    )

    split_metadata: dict[str, Any] = {
        "method": "purged_walk_forward_with_locked_holdout",
        "window_mode": plan.window_mode,
        "timestamp_group_count": plan.timestamp_group_count,
        "purge_groups": plan.purge_groups,
        "embargo_groups": plan.embargo_groups,
        "development": _window_metadata(plan.development, dataset.timestamps),
        "final_training": _window_metadata(
            plan.final_training,
            dataset.timestamps,
        ),
        "holdout_purge": _window_metadata(plan.holdout_purge, dataset.timestamps),
        "holdout_embargo": _window_metadata(
            plan.holdout_embargo,
            dataset.timestamps,
        ),
        "locked_holdout": {
            **_window_metadata(plan.locked_holdout, dataset.timestamps),
            "fingerprint_sha256": _window_fingerprint(
                dataset,
                plan.locked_holdout,
            ),
            "locked": True,
            "used_for_fit": False,
            "used_for_threshold_selection": False,
            "used_for_feature_selection": False,
            "used_for_hyperparameter_selection": False,
        },
        "folds": [
            {
                "index": fold.index,
                "train": _window_metadata(fold.train, dataset.timestamps),
                "purge": _window_metadata(fold.purge, dataset.timestamps),
                "calibration": _window_metadata(
                    fold.calibration,
                    dataset.timestamps,
                ),
                "embargo": _window_metadata(fold.embargo, dataset.timestamps),
                "validation": _window_metadata(
                    fold.validation,
                    dataset.timestamps,
                ),
            }
            for fold in plan.folds
        ],
    }
    evaluation_metadata = {
        "method": "purged_walk_forward",
        "seeds": seeds,
        "fold_count": len(plan.folds),
        "evaluation_count": len(records),
        "selection_trial_count": 1,
        "threshold_selection_source": "fold_calibration_only",
        "aggregate": "stitched_unique_oos_path_median_across_seeds",
        "fold_diagnostic_aggregate": "median_across_fold_seed_evaluations",
        "validation_metric_source": (
            "chronologically_stitched_disjoint_fold_validation_windows"
        ),
        "validation_evidence_semantics": {
            "unit": "unique_timestamp_symbol_observation",
            "counted_once_per_seed_path": True,
            "seed_paths_are_robustness_replicates": True,
            "seed_paths_add_evidence": False,
            "seed_aggregate": "median",
            "return_path_order": "dataset_chronological_index",
            "position_overlap_policy": "one_position_per_symbol_for_label_horizon",
            "quality_gate_metric_prefix": "validation_oos",
        },
        "stitched_oos": {
            "unique_sample_count": int(
                metrics["validation_oos_unique_samples"]
            ),
            "start_timestamp": _timestamp_at(
                dataset.timestamps,
                plan.folds[0].validation.start,
            ),
            "end_timestamp": _timestamp_at(
                dataset.timestamps,
                plan.folds[-1].validation.stop - 1,
            ),
            "fold_count": len(plan.folds),
            "seed_path_count": len(stitched_oos_seed_results),
            "fold_windows_disjoint": True,
            "seed_paths_share_observations": True,
        },
        "stitched_oos_seed_results": stitched_oos_seed_results,
        "seed_results": seed_results,
        "fold_results": fold_results,
        "fold_seed_results": records,
        "feature_selection_stability": feature_stability,
        "temporal_feature_reasoning": temporal_reasoning,
        "feature_ablation": feature_ablation,
        "promotion_scope_evidence": promotion_scope_evidence,
        "selection_bias_evidence": selection_bias_evidence,
        "pbo": selection_bias_evidence.get("pbo", {
            "available": False,
            "reason": "PBO_REQUIRES_A_RECORDED_MULTI_CANDIDATE_SELECTION_MATRIX",
        }),
        "deflated_sharpe_ratio": selection_bias_evidence.get(
            "deflated_sharpe_ratio",
            {
                "available": False,
                "reason": "DSR_REQUIRES_COMPLETE_SELECTION_TRIAL_HISTORY",
            },
        ),
        "profitability_claim": False,
        "readiness": "NOT_READY_UNTIL_ALL_SYSTEM_GATES_PASS",
    }
    return (
        final_model,
        decision_threshold,
        metrics,
        split_metadata,
        evaluation_metadata,
    )


def train(request: TrainRequest, settings: Settings) -> TrainResult:
    dataset = _validate_and_order(request, settings)
    if len(dataset.features) < settings.model_min_training_samples:
        metadata: dict[str, Any] = {}
        metrics = {
            "samples": float(len(dataset.features)),
            "minimum_required": float(settings.model_min_training_samples),
        }
        if is_symbol_scoped_unified_model(request.model_type):
            metrics.update(
                {
                    "per_symbol_sample_count": float(len(dataset.features)),
                    "per_symbol_minimum_sample_gate_passed": 0.0,
                    "per_symbol_estimator_contract_passed": 1.0,
                    "per_symbol_split_gate_passed": 0.0,
                    "quality_gate_passed": 0.0,
                }
            )
            metadata = {
                "training_symbol": dataset.training_symbol,
                "symbols": [dataset.training_symbol],
                "per_symbol_contract": {
                    "version": UNIFIED_PER_SYMBOL_CONTRACT_VERSION,
                    "pooled_estimator": False,
                    "promotion_allowed": False,
                    "reason": "PER_SYMBOL_TRAINING_SAMPLES_BELOW_MINIMUM",
                },
                "quality_gate": {
                    "passed": False,
                    "reasons": ["PER_SYMBOL_TRAINING_SAMPLES_BELOW_MINIMUM"],
                    "accuracy_or_auc_can_grant_promotion": False,
                },
            }
        return TrainResult(
            run_id=request.run_id,
            model_version="",
            status="rejected",
            algorithm=request.algorithm,
            metrics=metrics,
            metadata=metadata,
        )

    evaluation_metadata: dict[str, Any]
    use_walk_forward = request.validation_mode == "purged_walk_forward" or (
        request.validation_mode == "auto" and dataset.timestamps is not None
    )
    if use_walk_forward:
        walk_forward_result = _walk_forward_training(
            request,
            dataset,
            settings,
        )
        if isinstance(walk_forward_result, WalkForwardChunkPending):
            return TrainResult(
                run_id=request.run_id,
                model_version="",
                status="partial",
                algorithm=request.algorithm,
                metrics={
                    "walk_forward_completed_evaluation_count": float(
                        walk_forward_result.completed_evaluations
                    ),
                    "walk_forward_total_evaluation_count": float(
                        walk_forward_result.total_evaluations
                    ),
                    "walk_forward_chunk_progress": (
                        walk_forward_result.percent / 100.0
                    ),
                    "quality_gate_passed": 0.0,
                },
                metadata={
                    "training_chunk": {
                        "contract_version": WALK_FORWARD_CHUNK_CONTRACT,
                        "checkpointed": True,
                        "partial_model_persisted": False,
                        "completed_evaluations": (
                            walk_forward_result.completed_evaluations
                        ),
                        "total_evaluations": (
                            walk_forward_result.total_evaluations
                        ),
                        "percent": walk_forward_result.percent,
                        "next_stage": walk_forward_result.next_stage,
                        "dataset_fingerprint": (
                            walk_forward_result.dataset_fingerprint
                        ),
                        "configuration_fingerprint": (
                            walk_forward_result.configuration_fingerprint
                        ),
                        "split_fingerprint": (
                            walk_forward_result.split_fingerprint
                        ),
                        "research_only": True,
                        "execution_allowed": False,
                    },
                    "quality_gate": {
                        "passed": False,
                        "reasons": ["TRAINING_CHUNKS_INCOMPLETE"],
                        "accuracy_or_auc_can_grant_promotion": False,
                    },
                    "research_only": True,
                    "deployment_stage": "training_checkpoint_only",
                    "final_trade_decision": False,
                },
            )
        (
            model,
            decision_threshold,
            metrics,
            split_metadata,
            evaluation_metadata,
        ) = walk_forward_result
    else:
        split = (
            _purged_timestamp_split(
                dataset.timestamps,
                settings.model_validation_split,
                settings.model_test_split,
                request.purge_bars if request.purge_bars is not None else 4,
            )
            if dataset.timestamps is not None
            else _purged_split(
                len(dataset.features),
                settings.model_validation_split,
                settings.model_test_split,
                request.purge_gap_samples
                if request.purge_gap_samples is not None
                else settings.model_purge_gap_samples,
            )
        )
        training_classes = np.unique(dataset.encoded_labels[split.train])
        expected_classes = np.arange(len(dataset.label_classes))
        if not np.array_equal(training_classes, expected_classes):
            raise ValueError("TRAINING_SPLIT_MISSING_LABEL_CLASS")

        model = build_model(
            request.algorithm,
            len(dataset.label_classes),
            request.seed,
            settings,
            dataset.input_contract,
        )
        _fit_model(
            model,
            dataset.features[split.train],
            dataset.encoded_labels[split.train],
            (
                dataset.sample_weights[split.train]
                if dataset.sample_weights is not None
                else None
            ),
            _take_auxiliary_targets(
                dataset.auxiliary_targets,
                split.train,
            ),
        )
        decision_threshold, threshold_metrics = _select_decision_threshold(
            model,
            dataset,
            split.validation,
            settings,
            request.transaction_cost_bps,
        )
        metrics = {
            "samples": float(len(dataset.features)),
            "train_samples": float(split.train.stop - split.train.start),
            "validation_samples": float(
                split.validation.stop - split.validation.start
            ),
            "test_samples": float(split.test.stop - split.test.start),
            "purge_gap_samples": float(split.purge_gap_samples),
            "class_count": float(len(dataset.label_classes)),
            "decision_threshold": float(decision_threshold),
            "walk_forward_leakage_guard_passed": 0.0,
            "locked_holdout_used_for_selection": 1.0,
            **threshold_metrics,
        }
        metrics.update(
            _evaluate(
                model,
                dataset,
                split.validation,
                "validation",
                request.transaction_cost_bps,
                decision_threshold,
            )
        )
        metrics.update(
            _evaluate_stressed_costs(
                model,
                dataset,
                split.test,
                request.transaction_cost_bps,
                decision_threshold,
                max(1.0, settings.model_stress_cost_multiplier),
            )
        )
        metrics.update(
            _trend_following_baseline(
                dataset,
                split.validation,
                "baseline_trend_validation",
                request.transaction_cost_bps,
            )
        )
        metrics.update(
            _trend_following_baseline(
                dataset,
                split.test,
                "baseline_trend_test",
                request.transaction_cost_bps,
            )
        )
        metrics.update(
            _evaluate(
                model,
                dataset,
                split.test,
                "test",
                request.transaction_cost_bps,
                decision_threshold,
            )
        )
        split_metadata = {
            "method": "legacy_purged_train_validation_test",
            "purge_gap_samples": split.purge_gap_samples,
            "train": {
                "start_index": split.train.start,
                "end_index_exclusive": split.train.stop,
                "start_timestamp": _timestamp_at(
                    dataset.timestamps,
                    split.train.start,
                ),
                "end_timestamp": _timestamp_at(
                    dataset.timestamps,
                    split.train.stop - 1,
                ),
            },
            "validation": {
                "start_index": split.validation.start,
                "end_index_exclusive": split.validation.stop,
                "start_timestamp": _timestamp_at(
                    dataset.timestamps,
                    split.validation.start,
                ),
                "end_timestamp": _timestamp_at(
                    dataset.timestamps,
                    split.validation.stop - 1,
                ),
            },
            "test": {
                "start_index": split.test.start,
                "end_index_exclusive": split.test.stop,
                "start_timestamp": _timestamp_at(
                    dataset.timestamps,
                    split.test.start,
                ),
                "end_timestamp": _timestamp_at(
                    dataset.timestamps,
                    split.test.stop - 1,
                ),
            },
        }
        evaluation_metadata = {
            "method": "legacy_purged_split",
            "profitability_claim": False,
            "readiness": "NOT_READY_LEGACY_VALIDATION",
        }
    if is_symbol_scoped_unified_model(request.model_type):
        split_gate_passed = (
            metrics.get("walk_forward_leakage_guard_passed", 0.0) >= 1.0
            and metrics.get("train_samples", 0.0) > 0.0
            and metrics.get("validation_samples", 0.0) > 0.0
            and metrics.get("test_samples", 0.0) > 0.0
        )
        metrics.update(
            {
                "per_symbol_estimator_count": 1.0,
                "per_symbol_unique_symbol_count": float(
                    len(set(dataset.symbols or []))
                ),
                "per_symbol_sample_count": float(len(dataset.features)),
                "per_symbol_minimum_sample_gate_passed": float(
                    len(dataset.features) >= settings.model_min_training_samples
                ),
                "per_symbol_estimator_contract_passed": float(
                    dataset.training_symbol is not None
                    and set(dataset.symbols or []) == {dataset.training_symbol}
                ),
                "per_symbol_split_gate_passed": float(split_gate_passed),
                "per_symbol_horizon_contract_passed": float(
                    dataset.holding_period_minutes
                    == (
                        int(
                            str(request.model_type)
                            .removeprefix("unified_market_")
                            .removesuffix("m")
                        )
                        if is_primary_unified_model(request.model_type)
                        else 5
                    )
                ),
                "per_symbol_scope_gate_passed": float(
                    not is_primary_unified_model(request.model_type)
                    or (
                        metrics.get("promotion_scope_evidence_available", 0.0) >= 1.0
                        and metrics.get("promotion_validation_oos_scope_passed", 0.0) >= 1.0
                        and metrics.get("promotion_locked_holdout_scope_passed", 0.0) >= 1.0
                        and metrics.get("promotion_stress_scope_passed", 0.0) >= 1.0
                    )
                ),
            }
        )
        split_metadata["per_symbol_estimator"] = {
            "contract_version": UNIFIED_PER_SYMBOL_CONTRACT_VERSION,
            "training_symbol": dataset.training_symbol,
            "pooled_estimator": False,
            "split_gate_passed": split_gate_passed,
        }
        evaluation_metadata["per_symbol_estimator"] = {
            "contract_version": UNIFIED_PER_SYMBOL_CONTRACT_VERSION,
            "training_symbol": dataset.training_symbol,
            "sample_count": len(dataset.features),
            "promotion_unit": "one_symbol_one_horizon_one_estimator",
            "bundle_aggregation_can_override_failure": False,
        }
    if dataset.input_contract is not None:
        metrics.update(
            {
                "sequence_length": float(
                    dataset.input_contract["sequence_length"]
                ),
                "sequence_base_feature_count": float(
                    dataset.input_contract["base_feature_count"]
                ),
                "sequence_effective_sample_count": float(len(dataset.features)),
                "sequence_source_row_count": float(
                    dataset.input_contract["source_row_count"]
                ),
                "sequence_dropped_source_rows": float(
                    dataset.input_contract["dropped_source_rows"]
                ),
                "sequence_gap_reset_count": float(
                    dataset.input_contract["gap_reset_count"]
                ),
                "sequence_required_purge_bars": float(
                    dataset.input_contract["required_purge_bars"]
                ),
            }
        )
        split_metadata["sequence_input_contract"] = dataset.input_contract
        evaluation_metadata["sequence_input_contract"] = dataset.input_contract
    metrics, non_finite_metrics = _sanitize_metrics(metrics)
    if not isfinite(float(decision_threshold)):
        decision_threshold = 0.0
        metrics["decision_threshold"] = 0.0
        non_finite_metrics = sorted(
            set([*non_finite_metrics, "decision_threshold"])
        )
    split_metadata = _json_safe(split_metadata)
    evaluation_metadata = _json_safe(evaluation_metadata)

    quality_gate_passed, quality_gate_reasons = _quality_gate(
        metrics,
        dataset,
        settings,
        request.model_type,
    )
    if non_finite_metrics:
        quality_gate_passed = False
        if "NON_FINITE_EVALUATION_METRICS" not in quality_gate_reasons:
            quality_gate_reasons.append("NON_FINITE_EVALUATION_METRICS")
        evaluation_metadata["non_finite_metrics"] = non_finite_metrics
        evaluation_metadata["readiness"] = "NOT_READY_NON_FINITE_METRICS"
    metrics["non_finite_metric_count"] = float(len(non_finite_metrics))
    metrics["quality_gate_passed"] = float(quality_gate_passed)
    metrics["quality_gate_failure_count"] = float(len(quality_gate_reasons))
    profit_objective = net_profit_objective(
        metrics,
        maximum_drawdown=settings.model_max_test_drawdown,
        minimum_profit_factor=settings.model_min_scope_profit_factor,
        quality_gate_passed=quality_gate_passed,
    )
    metrics["net_profit_objective_passed"] = float(
        profit_objective["all_required_criteria_passed"] is True
    )
    evaluation_metadata["net_profit_objective"] = profit_objective
    evaluation_metadata["profitability_claim"] = False

    trained_at = datetime.now(timezone.utc)
    version_symbol = (
        f"-{dataset.training_symbol.lower()}"
        if dataset.training_symbol is not None
        else ""
    )
    version = (
        f"{request.model_type}{version_symbol}-"
        f"{trained_at.strftime('%Y%m%dT%H%M%S%fZ')}-"
        f"{uuid4().hex[:8]}"
    )
    artifact = settings.artifacts_path / f"{version}.joblib"
    temporary_artifact = Path(f"{artifact}.tmp")
    artifact_schema_version = (
        UNIFIED_PER_SYMBOL_ARTIFACT_SCHEMA_VERSION
        if is_symbol_scoped_unified_model(request.model_type)
        else (4 if dataset.input_contract is not None else 3)
    )
    decision_threshold_contract = (
        SIGNED_DIRECTION_THRESHOLD_CONTRACT
        if (
            dataset.group_ids is None
            and set(int(value) for value in dataset.label_classes.tolist())
            == {-1, 0, 1}
        )
        else None
    )
    research_only = (
        request.model_type in RESEARCH_ONLY_MODEL_TYPES
        or request.algorithm in {"tabm", *SEQUENCE_ALGORITHMS}
    )
    metadata: dict[str, Any] = {
        "artifact_schema_version": artifact_schema_version,
        "trained_at": trained_at.isoformat(),
        "sample_count": len(dataset.features),
        "symbols": sorted(set(dataset.symbols or [])),
        "training_symbol": dataset.training_symbol,
        "horizon_minutes": dataset.holding_period_minutes,
        "timestamp_start": dataset.timestamps[0] if dataset.timestamps else None,
        "timestamp_end": dataset.timestamps[-1] if dataset.timestamps else None,
        "feature_fingerprint": sha256(
            "\x1f".join(dataset.feature_names).encode("utf-8")
        ).hexdigest(),
        "bundle_id": request.bundle_id,
        "state_version": request.state_version,
        "dataset_version": request.dataset_version,
        "dataset_manifest_id": request.dataset_manifest_id,
        "feature_set_version": request.feature_set_version,
        "cost_model_version": request.cost_model_version,
        "code_commit": request.code_commit,
        "seed": request.seed,
        "label_contract": request.label_contract,
        "split": split_metadata,
        "evaluation": evaluation_metadata,
        "transaction_cost_bps": request.transaction_cost_bps,
        "has_realized_returns": dataset.returns is not None,
        "has_per_sample_transaction_costs": dataset.transaction_costs is not None,
        "has_per_sample_weights": dataset.sample_weights is not None,
        "has_evaluation_sample_weights": (
            dataset.evaluation_sample_weights is not None
        ),
        "has_fast_profit_auxiliary_targets": (
            dataset.auxiliary_targets is not None
        ),
        "sample_weight_contract": (
            "position_balanced_equal_total_episode_weight"
            if dataset.group_ids is not None and dataset.sample_weights is not None
            else (
                request.label_contract.get("sampleWeightContract")
                if (
                    dataset.sample_weights is not None
                    and isinstance(request.label_contract, dict)
                    and isinstance(
                        request.label_contract.get("sampleWeightContract"),
                        str,
                    )
                )
                else (
                    "caller_supplied_positive_finite_mean_unconstrained"
                    if dataset.sample_weights is not None
                    else None
                )
            )
        ),
        "evaluation_sample_weight_contract": (
            request.label_contract.get("evaluationSampleWeightContract")
            if (
                dataset.evaluation_sample_weights is not None
                and isinstance(request.label_contract, dict)
                and isinstance(
                    request.label_contract.get(
                        "evaluationSampleWeightContract"
                    ),
                    str,
                )
            )
            else (
                "caller_supplied_positive_finite"
                if dataset.evaluation_sample_weights is not None
                else None
            )
        ),
        "group_count": len(set(dataset.group_ids)) if dataset.group_ids is not None else None,
        "group_contract": (
            "one_position_episode_first_exit_terminates"
            if dataset.group_ids is not None
            else None
        ),
        "decision_threshold": decision_threshold,
        "decision_threshold_contract": decision_threshold_contract,
        "input_contract": dataset.input_contract,
        "quality_gate": {
            "passed": quality_gate_passed,
            "reasons": quality_gate_reasons,
            "validation_metric_source": (
                "validation_oos_stitched_seed_median"
                if metrics.get("walk_forward_leakage_guard_passed", 0.0) >= 1.0
                else "legacy_validation_split"
            ),
            "require_return_metrics": settings.model_require_return_metrics,
            "require_positive_validation_return": settings.model_require_positive_validation_return,
            "require_positive_test_return": settings.model_require_positive_test_return,
            "minimum_test_balanced_accuracy": settings.model_min_test_balanced_accuracy,
            "minimum_test_roc_auc": settings.model_min_test_roc_auc,
            "minimum_validation_directional_hit_rate": settings.model_min_validation_directional_hit_rate,
            "minimum_test_directional_hit_rate": settings.model_min_test_directional_hit_rate,
            "minimum_test_sharpe": settings.model_min_test_sharpe,
            "maximum_test_drawdown": settings.model_max_test_drawdown,
            "stress_cost_multiplier": settings.model_stress_cost_multiplier,
            "minimum_stress_test_return": settings.model_min_stress_test_return,
            "minimum_validation_active_trades": settings.model_min_validation_active_trades,
            "maximum_validation_active_trade_rate": settings.model_max_validation_active_trade_rate,
            "minimum_test_active_trades": settings.model_min_test_active_trades,
            "require_outperform_trend_baseline": settings.model_require_outperform_trend_baseline,
            "require_walk_forward": settings.model_require_walk_forward,
            "minimum_walk_forward_folds": (
                settings.model_sequence_min_walk_forward_folds
                if (
                    isinstance(dataset.input_contract, dict)
                    and dataset.input_contract.get("kind") == "causal_sequence"
                )
                else settings.model_walk_forward_folds
            ),
            "minimum_walk_forward_seeds": settings.model_walk_forward_min_seeds,
            "require_hard_promotion_evidence": settings.model_require_hard_promotion_evidence,
            "minimum_scope_active_trades": settings.model_min_scope_active_trades,
            "minimum_scope_net_expectancy_exclusive": settings.model_min_scope_net_expectancy,
            "minimum_scope_profit_factor_exclusive": settings.model_min_scope_profit_factor,
            "minimum_feature_stability_records": settings.model_min_feature_stability_records,
            "minimum_selection_trial_count": settings.model_min_selection_trial_count,
            "maximum_probability_of_backtest_overfitting": settings.model_max_probability_of_backtest_overfitting,
            "minimum_deflated_sharpe_probability": settings.model_min_deflated_sharpe_probability,
            "accuracy_or_auc_can_grant_promotion": False,
        },
        "net_profit_objective": profit_objective,
        "strategy_benchmarks": {
            "trend_following_consensus": {
                "optimized": False,
                "execution_allowed": False,
                "description": "EMA trend and 16-bar momentum consensus with regime and spread filters",
            }
        },
        "research_only": research_only,
        "deployment_stage": (
            "challenger_shadow"
            if research_only
            else "quality_gated_candidate"
        ),
        "final_trade_decision": False,
    }
    if is_symbol_scoped_unified_model(request.model_type):
        metadata["per_symbol_contract"] = {
            "version": UNIFIED_PER_SYMBOL_CONTRACT_VERSION,
            "training_symbol": dataset.training_symbol,
            "horizon_minutes": dataset.holding_period_minutes,
            "estimator_count": 1,
            "pooled_estimator": False,
            "artifact_schema_version": artifact_schema_version,
            "minimum_sample_gate_passed": bool(
                metrics.get("per_symbol_minimum_sample_gate_passed", 0.0)
            ),
            "split_gate_passed": bool(
                metrics.get("per_symbol_split_gate_passed", 0.0)
            ),
            "scope_gate_passed": bool(
                metrics.get("promotion_scope_evidence_available", 0.0)
                and metrics.get("promotion_validation_oos_scope_passed", 0.0)
                and metrics.get("promotion_locked_holdout_scope_passed", 0.0)
                and metrics.get("promotion_stress_scope_passed", 0.0)
            ),
            "bundle_aggregation_can_override_failure": False,
        }
    if isinstance(model, TabMClassifier):
        metadata["neural_challenger"] = {
            "architecture": "neural_tabm_v1",
            "implementation": model.architecture_,
            "parameter_count": model.parameter_count_,
            "ensemble_size": model.ensemble_size_,
            "epochs": model.epochs,
            "batch_size": model.batch_size,
            "learning_rate": model.learning_rate,
            "weight_decay": model.weight_decay,
            "n_blocks": model.n_blocks,
            "d_block": model.d_block,
            "dropout": model.dropout,
            "class_weight": model.class_weight,
            "seed": model.seed,
            "device_used_for_training": model.device_used_for_training_,
            "final_training_loss": (
                model.loss_history_[-1] if model.loss_history_ else None
            ),
            "epoch_curves": {
                "training_loss": [float(value) for value in model.loss_history_]
            },
            "library_versions": model.library_versions_,
            "research_only": True,
            "execution_allowed": False,
        }
    elif isinstance(model, CausalStateSpaceClassifier):
        metadata["neural_challenger"] = {
            "architecture": "causal_ssm_v1",
            "implementation": model.architecture_,
            "parameter_count": model.parameter_count_,
            "sequence_length": model.sequence_length,
            "base_feature_count": model.feature_count,
            "d_model": model.d_model,
            "d_state": model.d_state,
            "layers": model.layers,
            "feedforward_multiplier": model.feedforward_multiplier,
            "receptive_field": model.receptive_field_,
            "dropout": model.dropout,
            "epochs": model.epochs,
            "batch_size": model.batch_size,
            "learning_rate": model.learning_rate,
            "weight_decay": model.weight_decay,
            "class_weight": model.class_weight,
            "seed": model.seed,
            "device_used_for_training": model.device_used_for_training_,
            "final_training_loss": (
                model.loss_history_[-1] if model.loss_history_ else None
            ),
            "epoch_curves": {
                "training_loss": [float(value) for value in model.loss_history_]
            },
            "library_versions": model.library_versions_,
            "input_contract": dataset.input_contract,
            "normalization": "fold_local_per_base_feature",
            "state_space_contract": "stable_diagonal_causal_scan_v1",
            "official_mamba": False,
            "research_only": True,
            "execution_allowed": False,
        }
    elif isinstance(model, PatchTSTLiteClassifier):
        metadata["neural_challenger"] = {
            "architecture": "patchtst_lite_v1",
            "implementation": model.architecture_,
            "parameter_count": model.parameter_count_,
            "sequence_length": model.sequence_length,
            "base_feature_count": model.feature_count,
            "patch_length": model.patch_length,
            "patch_stride": model.patch_stride,
            "patch_count": model.patch_count_,
            "d_model": model.d_model,
            "n_heads": model.n_heads,
            "encoder_layers": model.encoder_layers,
            "feedforward_multiplier": model.feedforward_multiplier,
            "receptive_field": model.receptive_field_,
            "dropout": model.dropout,
            "epochs": model.epochs,
            "batch_size": model.batch_size,
            "learning_rate": model.learning_rate,
            "weight_decay": model.weight_decay,
            "class_weight": model.class_weight,
            "seed": model.seed,
            "device_used_for_training": model.device_used_for_training_,
            "final_training_loss": (
                model.loss_history_[-1] if model.loss_history_ else None
            ),
            "epoch_curves": {
                "training_loss": [float(value) for value in model.loss_history_]
            },
            "library_versions": model.library_versions_,
            "input_contract": dataset.input_contract,
            "normalization": "fold_local_per_base_feature",
            "channel_independent": True,
            "research_only": True,
            "execution_allowed": False,
        }
    elif isinstance(model, TemporalConvClassifier):
        metadata["neural_challenger"] = {
            "architecture": "causal_tcn_v1",
            "implementation": model.architecture_,
            "parameter_count": model.parameter_count_,
            "sequence_length": model.sequence_length,
            "base_feature_count": model.feature_count,
            "hidden_channels": model.hidden_channels,
            "levels": model.levels,
            "kernel_size": model.kernel_size,
            "receptive_field": model.receptive_field_,
            "dropout": model.dropout,
            "epochs": model.epochs,
            "batch_size": model.batch_size,
            "learning_rate": model.learning_rate,
            "weight_decay": model.weight_decay,
            "class_weight": model.class_weight,
            "seed": model.seed,
            "device_used_for_training": model.device_used_for_training_,
            "final_training_loss": (
                model.loss_history_[-1] if model.loss_history_ else None
            ),
            "epoch_curves": {
                "training_loss": [float(value) for value in model.loss_history_]
            },
            "library_versions": model.library_versions_,
            "input_contract": dataset.input_contract,
            "normalization": "fold_local_per_base_feature",
            "research_only": True,
            "execution_allowed": False,
        }
    if isinstance(model, TemporalConvClassifier):
        neural_metadata = metadata["neural_challenger"]
        neural_metadata["pretraining"] = {
            "contract_version": "causal-masked-final-step-reconstruction-v1",
            "enabled": model.pretrain_epochs > 0,
            "epochs": model.pretrain_epochs,
            "mask_ratio": model.pretrain_mask_ratio,
            "loss_history": [
                float(value) for value in model.pretraining_loss_history_
            ],
            "train_fold_only": True,
            "validation_or_holdout_used": False,
        }
        neural_metadata["epoch_curves"]["total_multitask_loss"] = [
            float(value) for value in model.total_loss_history_
        ]
        if model.fast_profit_auxiliary_contract_ is not None:
            neural_metadata["fast_profit_multitask"] = {
                "contract": model.fast_profit_auxiliary_contract_,
                "auxiliary_loss_weight": model.auxiliary_loss_weight,
                "target_summary": model.fast_profit_auxiliary_target_summary_,
                "epoch_curves": {
                    name: [float(value) for value in values]
                    for name, values in model.auxiliary_loss_history_.items()
                },
                "oos_metric_prefixes": [
                    "validation_aux_",
                    "test_aux_",
                ],
                "quality_gate_authority": False,
                "research_only": True,
                "execution_allowed": False,
            }
    payload = {
        "artifact_schema_version": artifact_schema_version,
        "model": model,
        "model_version": version,
        "model_type": request.model_type,
        "algorithm": request.algorithm,
        "research_only": research_only,
        "deployment_stage": (
            "challenger_shadow"
            if research_only
            else "quality_gated_candidate"
        ),
        "final_trade_decision": False,
        "feature_count": dataset.features.shape[1],
        "base_feature_count": len(dataset.feature_names),
        "feature_names": dataset.feature_names,
        "symbols": sorted(set(dataset.symbols or [])),
        "training_symbol": dataset.training_symbol,
        "horizon_minutes": dataset.holding_period_minutes,
        "per_symbol_contract_version": (
            UNIFIED_PER_SYMBOL_CONTRACT_VERSION
            if is_symbol_scoped_unified_model(request.model_type)
            else None
        ),
        "pooled_estimator": (
            False if is_symbol_scoped_unified_model(request.model_type) else None
        ),
        "input_contract": dataset.input_contract,
        "bundle_id": request.bundle_id,
        "state_version": request.state_version,
        "dataset_version": request.dataset_version,
        "dataset_manifest_id": request.dataset_manifest_id,
        "feature_set_version": request.feature_set_version,
        "cost_model_version": request.cost_model_version,
        "code_commit": request.code_commit,
        "seed": request.seed,
        "label_contract": request.label_contract,
        "fast_profit_auxiliary_contract": (
            model.fast_profit_auxiliary_contract_
            if isinstance(model, TemporalConvClassifier)
            else None
        ),
        "label_classes": [int(value) for value in dataset.label_classes.tolist()],
        "decision_threshold": decision_threshold,
        **(
            {"decision_threshold_contract": decision_threshold_contract}
            if decision_threshold_contract is not None
            else {}
        ),
        "trained_at": trained_at.isoformat(),
        "metrics": metrics,
        "net_profit_objective": profit_objective,
        "metadata": metadata,
        "library_versions": {
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
            **(
                model.library_versions_
                if isinstance(model, (TabMClassifier, TemporalConvClassifier))
                else {}
            ),
        },
    }
    joblib.dump(payload, temporary_artifact)
    temporary_artifact.replace(artifact)
    artifact_hash = sha256(artifact.read_bytes()).hexdigest()
    checksum_path = Path(f"{artifact}.sha256")
    temporary_checksum = Path(f"{checksum_path}.tmp")
    temporary_checksum.write_text(
        f"{artifact_hash}  {artifact.name}\n",
        encoding="ascii",
    )
    temporary_checksum.replace(checksum_path)
    metadata["artifact_hash_sha256"] = artifact_hash
    # Delete evaluation-only evidence only after the complete model artifact
    # and checksum are durable. A crash during the final fit therefore repeats
    # only that final fit and can never publish a partial PatchTST model.
    _remove_walk_forward_chunk_checkpoint(request, settings)
    return TrainResult(
        run_id=request.run_id,
        model_version=version,
        status="trained" if quality_gate_passed else "rejected",
        algorithm=request.algorithm,
        metrics=metrics,
        artifact_path=str(artifact.resolve()),
        metadata=metadata,
    )
