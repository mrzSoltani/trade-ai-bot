from __future__ import annotations

from collections import defaultdict
from math import isfinite
from typing import Any

import numpy as np


TEMPORAL_REASONING_CONTRACT = "per-symbol-temporal-feature-reasoning-v1"
NET_PROFIT_OBJECTIVE_CONTRACT = "net-profit-after-cost-and-risk-v1"


def oos_feature_association(
    features: np.ndarray,
    decoded_targets: np.ndarray,
    base_feature_count: int,
) -> np.ndarray:
    """Pearson association with a frozen-policy OOS outcome, report only.

    Sequence matrices are flattened T×F by the trainer; only the causal last
    step is used here so one base feature receives one interpretable value.
    For trading heads the outcome is net strategy return after cost; callers
    may explicitly use a decoded label only for non-return tasks. The outcome
    is never used to fit or select the model being evaluated.
    """

    matrix = np.asarray(features, dtype=np.float64)
    target = np.asarray(decoded_targets, dtype=np.float64).reshape(-1)
    if (
        matrix.ndim != 2
        or len(matrix) != len(target)
        or base_feature_count < 1
        or matrix.shape[1] % base_feature_count != 0
    ):
        return np.zeros(max(0, base_feature_count), dtype=np.float64)
    latest = matrix[:, -base_feature_count:]
    finite_rows = np.isfinite(target) & np.isfinite(latest).all(axis=1)
    if int(np.sum(finite_rows)) < 3:
        return np.zeros(base_feature_count, dtype=np.float64)
    x = latest[finite_rows]
    y = target[finite_rows]
    y = y - np.mean(y)
    y_scale = float(np.sqrt(np.sum(y * y)))
    if not isfinite(y_scale) or y_scale <= 0:
        return np.zeros(base_feature_count, dtype=np.float64)
    centered = x - np.mean(x, axis=0)
    denominator = np.sqrt(np.sum(centered * centered, axis=0)) * y_scale
    numerator = np.sum(centered * y[:, None], axis=0)
    association = np.divide(
        numerator,
        denominator,
        out=np.zeros(base_feature_count, dtype=np.float64),
        where=denominator > 0,
    )
    return np.clip(np.nan_to_num(association), -1.0, 1.0)


def _normalized(values: np.ndarray) -> np.ndarray:
    vector = np.maximum(0.0, np.asarray(values, dtype=np.float64).reshape(-1))
    total = float(np.sum(vector))
    return vector / total if isfinite(total) and total > 0 else np.zeros_like(vector)


def _median_numeric(records: list[dict[str, Any]], key: str) -> float | None:
    values = [
        float(record["metrics"][key])
        for record in records
        if isinstance(record.get("metrics"), dict)
        and isinstance(record["metrics"].get(key), (int, float))
        and isfinite(float(record["metrics"][key]))
    ]
    return float(np.median(values)) if values else None


def _hypothesis_family(feature_name: str) -> str | None:
    name = feature_name.lower()
    if "spread" in name:
        return "cost_and_liquidity_regime"
    if any(token in name for token in ("atr", "volatility", "range_")):
        return "volatility_term_structure"
    if any(token in name for token in ("return", "ema_", "trend", "autocorrelation")):
        return "momentum_reversal_interaction"
    if any(token in name for token in ("session_", "hour_", "weekday_")):
        return "session_time_interaction"
    if name.startswith("cal_"):
        return "event_surprise_and_decay"
    if name.startswith("news_"):
        return "news_conflict_and_decay"
    if "volume" in name or "tick" in name:
        return "tick_activity_liquidity_proxy"
    if any(token in name for token in ("compression", "breakout", "gap_")):
        return "compression_breakout_timing"
    return None


def temporal_feature_reasoning(
    records: list[dict[str, Any]],
    feature_names: list[str],
    *,
    algorithm: str,
    training_symbol: str | None,
    horizon_minutes: int | None,
    maximum_features: int = 16,
) -> dict[str, Any]:
    """Describe time-varying evidence without changing a fitted model.

    Native gain/coefficient is algorithm-specific when available. Every model,
    including neural sequence models, also receives OOS target association.
    Those associations and generated hypotheses are diagnostic only and can
    become real inputs only in a future versioned train/locked-OOS trial.
    """

    if not feature_names:
        return {
            "available": False,
            "contract_version": TEMPORAL_REASONING_CONTRACT,
            "reason": "FEATURE_NAMES_REQUIRED",
        }
    usable = [
        record
        for record in records
        if isinstance(record.get("fold"), int)
        and isinstance(record.get("association"), np.ndarray)
        and len(record["association"]) == len(feature_names)
    ]
    if not usable:
        return {
            "available": False,
            "contract_version": TEMPORAL_REASONING_CONTRACT,
            "reason": "OOS_PERIOD_REASONING_UNAVAILABLE",
        }

    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for record in usable:
        grouped[int(record["fold"])].append(record)
    periods: list[dict[str, Any]] = []
    period_scores: list[np.ndarray] = []
    selected_sets: list[set[str]] = []
    maximum = max(1, min(50, int(maximum_features)))
    metric_names = (
        "validation_active_trades",
        "validation_net_return_proxy",
        "validation_net_expectancy_proxy",
        "validation_profit_factor_proxy",
        "validation_sharpe_proxy",
        "validation_max_drawdown_proxy",
    )
    for fold in sorted(grouped):
        fold_records = grouped[fold]
        association_kinds = sorted({
            str(record.get("association_kind", "unknown"))
            for record in fold_records
        })
        associations = np.vstack([record["association"] for record in fold_records])
        association = np.median(associations, axis=0)
        native_values = [
            record["importance"]
            for record in fold_records
            if isinstance(record.get("importance"), np.ndarray)
            and len(record["importance"]) == len(feature_names)
        ]
        native = np.median(np.vstack(native_values), axis=0) if native_values else None
        association_score = _normalized(np.abs(association))
        score = (
            .65 * _normalized(native) + .35 * association_score
            if native is not None
            else association_score
        )
        order = np.argsort(-score)[:maximum]
        top = [
            {
                "name": feature_names[int(index)],
                "reasoning_score": float(score[index]),
                "oos_outcome_association": float(association[index]),
                "native_importance": (
                    float(native[index]) if native is not None else None
                ),
            }
            for index in order
            if score[index] > 0
        ]
        selected_sets.append({row["name"] for row in top})
        period_scores.append(score)
        starts = sorted(
            str(record["period_start"])
            for record in fold_records
            if record.get("period_start")
        )
        ends = sorted(
            str(record["period_end"])
            for record in fold_records
            if record.get("period_end")
        )
        periods.append({
            "fold": fold,
            "period_start": starts[0] if starts else None,
            "period_end": ends[-1] if ends else None,
            "seed_count": len({int(record.get("seed", -1)) for record in fold_records}),
            "reasoning_kind": (
                "native_importance_plus_oos_outcome_association"
                if native is not None
                else "oos_outcome_association_fallback"
            ),
            "association_targets": association_kinds,
            "profitability": {
                key.removeprefix("validation_"): _median_numeric(fold_records, key)
                for key in metric_names
            },
            "top_features": top,
        })

    score_matrix = np.vstack(period_scores)
    median_score = np.median(score_matrix, axis=0)
    frequency = np.mean(score_matrix > 0, axis=0)
    stable_order = np.argsort(-(median_score * frequency))[:maximum]
    stable = [
        {
            "name": feature_names[int(index)],
            "median_reasoning_score": float(median_score[index]),
            "period_frequency": float(frequency[index]),
        }
        for index in stable_order
        if median_score[index] > 0
    ]
    first = period_scores[0]
    last = period_scores[-1]
    delta = last - first
    emerging_order = np.argsort(-delta)[:maximum]
    fading_order = np.argsort(delta)[:maximum]
    emerging = [
        {
            "name": feature_names[int(index)],
            "score_change": float(delta[index]),
            "latest_score": float(last[index]),
        }
        for index in emerging_order
        if delta[index] > 0 and last[index] > 0
    ]
    fading = [
        {
            "name": feature_names[int(index)],
            "score_change": float(delta[index]),
            "earliest_score": float(first[index]),
        }
        for index in fading_order
        if delta[index] < 0 and first[index] > 0
    ]
    adjacent = []
    for index in range(1, len(period_scores)):
        union = selected_sets[index - 1] | selected_sets[index]
        overlap = selected_sets[index - 1] & selected_sets[index]
        adjacent.append({
            "from_fold": periods[index - 1]["fold"],
            "to_fold": periods[index]["fold"],
            "top_feature_jaccard": float(len(overlap) / len(union)) if union else 1.0,
            "reasoning_total_variation": float(
                .5 * np.sum(np.abs(period_scores[index] - period_scores[index - 1]))
            ),
        })
    hypothesis_sources = [row["name"] for row in emerging[:8]]
    hypotheses: list[dict[str, Any]] = []
    for family in dict.fromkeys(
        candidate
        for candidate in (_hypothesis_family(name) for name in hypothesis_sources)
        if candidate is not None
    ):
        sources = [name for name in hypothesis_sources if _hypothesis_family(name) == family]
        hypotheses.append({
            "family": family,
            "source_features": sources,
            "status": "unvalidated_research_hypothesis",
            "required_next_step": (
                "versioned_feature_definition_then_purged_walk_forward_and_untouched_locked_holdout"
            ),
            "automatic_feature_addition": False,
            "execution_authority": False,
        })

    starts = [period["period_start"] for period in periods if period["period_start"]]
    ends = [period["period_end"] for period in periods if period["period_end"]]
    return {
        "available": True,
        "contract_version": TEMPORAL_REASONING_CONTRACT,
        "algorithm": algorithm,
        "training_symbol": training_symbol,
        "horizon_minutes": horizon_minutes,
        "coverage": {
            "period_start": min(starts) if starts else None,
            "period_end": max(ends) if ends else None,
            "independent_period_count": len(periods),
        },
        "periods": periods,
        "adjacent_period_drift": adjacent,
        "stable_features": stable,
        "emerging_features": emerging,
        "fading_features": fading,
        "candidate_feature_hypotheses": hypotheses,
        "semantics": "algorithm_reasoning_and_oos_association_not_causality",
        "weight_application": "none_report_only",
        "promotion_authority": False,
        "warning": (
            "importance can move between correlated features; hypotheses require "
            "a new versioned feature and untouched OOS validation"
        ),
    }


def net_profit_objective(
    metrics: dict[str, float],
    *,
    maximum_drawdown: float,
    minimum_profit_factor: float,
    quality_gate_passed: bool,
) -> dict[str, Any]:
    def value(*keys: str) -> float | None:
        for key in keys:
            candidate = metrics.get(key)
            if isinstance(candidate, (int, float)) and isfinite(float(candidate)):
                return float(candidate)
        return None

    validation_return = value("validation_oos_net_return_proxy", "validation_net_return_proxy")
    validation_expectancy = value("validation_oos_net_expectancy_proxy", "validation_net_expectancy_proxy")
    validation_pf = value("validation_oos_profit_factor_proxy", "validation_profit_factor_proxy")
    holdout_return = value("test_net_return_proxy")
    holdout_expectancy = value("test_net_expectancy_proxy")
    holdout_pf = value("test_profit_factor_proxy")
    holdout_drawdown = value("test_max_drawdown_proxy")
    stress_return = value("stress_test_net_return_proxy")
    criteria = {
        "stitched_oos_net_return_positive": validation_return is not None and validation_return > 0,
        "stitched_oos_net_expectancy_positive": validation_expectancy is not None and validation_expectancy > 0,
        "stitched_oos_profit_factor_above_floor": validation_pf is not None and validation_pf > minimum_profit_factor,
        "locked_holdout_net_return_positive": holdout_return is not None and holdout_return > 0,
        "locked_holdout_net_expectancy_positive": holdout_expectancy is not None and holdout_expectancy > 0,
        "locked_holdout_profit_factor_above_floor": holdout_pf is not None and holdout_pf > minimum_profit_factor,
        "locked_holdout_drawdown_within_limit": holdout_drawdown is not None and holdout_drawdown >= -abs(maximum_drawdown),
        "stress_net_return_positive": stress_return is not None and stress_return > 0,
        "full_quality_gate_passed": bool(quality_gate_passed),
    }
    return {
        "contract_version": NET_PROFIT_OBJECTIVE_CONTRACT,
        "primary_definition": (
            "positive net expectancy and compounded return after per-sample spread, "
            "slippage/cost assumptions, with profit factor above one and bounded drawdown"
        ),
        "accuracy_or_auc_is_profit": False,
        "evaluation_order": [
            "purged_chronological_stitched_oos",
            "untouched_locked_holdout",
            "higher_cost_stress",
            "future_broker_demo_prequential_canary",
        ],
        "thresholds": {
            "minimum_profit_factor_exclusive": float(minimum_profit_factor),
            "maximum_locked_holdout_drawdown": float(abs(maximum_drawdown)),
        },
        "observed": {
            "stitched_oos_net_return": validation_return,
            "stitched_oos_net_expectancy": validation_expectancy,
            "stitched_oos_profit_factor": validation_pf,
            "locked_holdout_net_return": holdout_return,
            "locked_holdout_net_expectancy": holdout_expectancy,
            "locked_holdout_profit_factor": holdout_pf,
            "locked_holdout_max_drawdown": holdout_drawdown,
            "stress_net_return": stress_return,
        },
        "criteria": criteria,
        "all_required_criteria_passed": all(criteria.values()),
        "guarantees_future_profit": False,
    }
