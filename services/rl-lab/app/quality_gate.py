from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping

from .config import Settings


@dataclass(frozen=True)
class PolicyQualityGateResult:
    passed: bool
    rejection_reasons: tuple[str, ...]
    thresholds: dict[str, float]


def _finite_metric(
    metrics: Mapping[str, float],
    name: str,
) -> float | None:
    value = metrics.get(name)
    if value is None:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def evaluate_policy_quality(
    metrics: Mapping[str, float],
    settings: Settings,
) -> PolicyQualityGateResult:
    """Gate a frozen RL policy using selection and locked evidence.

    The metric contract is intentionally version-breaking and fail-closed.
    Legacy metrics named only ``validation_*``/``walk_forward_*`` cannot pass:
    selection evidence must be identified explicitly, and the final return,
    risk, activity, and stressed return must come from an untouched locked
    holdout evaluated after training/selection has stopped.
    """

    thresholds = {
        "minSelectionValidationReturnExclusive": float(
            settings.rl_min_validation_return
        ),
        "minSelectionWalkForwardReturnExclusive": float(
            settings.rl_min_walk_forward_return
        ),
        "minSelectionWalkForwardSharpeExclusive": float(
            settings.rl_min_walk_forward_sharpe
        ),
        "minLockedHoldoutReturnExclusive": float(
            settings.rl_min_validation_return
        ),
        "minLockedHoldoutSharpeExclusive": float(
            settings.rl_min_walk_forward_sharpe
        ),
        "maxDrawdownInclusive": float(settings.rl_max_quality_drawdown),
        "lockedHoldoutStressCostMultiplier": float(
            settings.rl_stress_cost_multiplier
        ),
        "minLockedHoldoutStressReturnExclusive": float(
            settings.rl_min_stress_cost_return
        ),
        "minSelectionValidationTradesInclusive": float(
            settings.rl_min_validation_trades
        ),
        "minLockedHoldoutTradesInclusive": float(
            settings.rl_min_validation_trades
        ),
        "minSelectionWalkForwardTradesInclusive": float(
            settings.rl_min_walk_forward_trades
        ),
        "minSelectionWalkForwardTradesPerFoldInclusive": float(
            settings.rl_min_walk_forward_trades_per_fold
        ),
        "minSelectionWalkForwardFoldsInclusive": float(
            settings.rl_min_quality_walk_forward_folds
        ),
        "minSelectionWalkForwardMeanExposureInclusive": float(
            settings.rl_min_walk_forward_mean_exposure
        ),
        "minSelectionWalkForwardMedianReturnExclusive": float(
            settings.rl_min_walk_forward_median_return
        ),
        "minSelectionWalkForwardWorstReturnInclusive": float(
            settings.rl_min_walk_forward_worst_return
        ),
    }
    reasons: list[str] = []

    split_valid = _finite_metric(metrics, "temporal_split_contract_valid")
    locked_evaluated = _finite_metric(metrics, "locked_holdout_evaluated")
    locked_samples = _finite_metric(metrics, "locked_holdout_samples")
    locked_transitions = _finite_metric(metrics, "locked_holdout_transitions")
    if split_valid != 1.0:
        reasons.append("TEMPORAL_SPLIT_CONTRACT_NOT_PROVEN")
    if locked_evaluated != 1.0:
        reasons.append("LOCKED_HOLDOUT_EVALUATION_NOT_PROVEN")
    if locked_samples is None or locked_samples < 3:
        reasons.append("LOCKED_HOLDOUT_SAMPLES_MISSING_OR_INSUFFICIENT")
    if locked_transitions is None or locked_transitions < 1:
        reasons.append("LOCKED_HOLDOUT_TRANSITIONS_MISSING_OR_INSUFFICIENT")

    selection_return = _finite_metric(
        metrics,
        "selection_validation_total_return",
    )
    selection_walk_return = _finite_metric(
        metrics,
        "selection_walk_forward_mean_return",
    )
    selection_walk_sharpe = _finite_metric(
        metrics,
        "selection_walk_forward_mean_sharpe",
    )
    selection_drawdown = _finite_metric(
        metrics,
        "selection_validation_max_drawdown",
    )
    selection_walk_drawdown = _finite_metric(
        metrics,
        "selection_walk_forward_max_drawdown",
    )
    selection_walk_folds = _finite_metric(
        metrics,
        "selection_walk_forward_folds",
    )
    selection_trades = _finite_metric(
        metrics,
        "selection_validation_number_of_trades",
    )
    selection_walk_trades = _finite_metric(
        metrics,
        "selection_walk_forward_number_of_trades",
    )
    minimum_fold_trades = _finite_metric(
        metrics,
        "selection_walk_forward_minimum_fold_trades",
    )
    mean_exposure = _finite_metric(
        metrics,
        "selection_walk_forward_mean_exposure",
    )
    median_return = _finite_metric(
        metrics,
        "selection_walk_forward_median_return",
    )
    worst_return = _finite_metric(
        metrics,
        "selection_walk_forward_worst_return",
    )

    if selection_return is None:
        reasons.append("MISSING_OR_INVALID_SELECTION_VALIDATION_RETURN")
    elif selection_return <= settings.rl_min_validation_return:
        reasons.append("SELECTION_VALIDATION_RETURN_NOT_ABOVE_MINIMUM")
    if selection_walk_return is None:
        reasons.append("MISSING_OR_INVALID_SELECTION_WALK_FORWARD_RETURN")
    elif selection_walk_return <= settings.rl_min_walk_forward_return:
        reasons.append("SELECTION_WALK_FORWARD_RETURN_NOT_ABOVE_MINIMUM")
    if selection_walk_sharpe is None:
        reasons.append("MISSING_OR_INVALID_SELECTION_WALK_FORWARD_SHARPE")
    elif selection_walk_sharpe <= settings.rl_min_walk_forward_sharpe:
        reasons.append("SELECTION_WALK_FORWARD_SHARPE_NOT_ABOVE_MINIMUM")
    if (
        selection_walk_folds is None
        or selection_walk_folds < settings.rl_min_quality_walk_forward_folds
    ):
        reasons.append("SELECTION_WALK_FORWARD_FOLDS_BELOW_MINIMUM")
    if (
        selection_trades is None
        or selection_trades < settings.rl_min_validation_trades
    ):
        reasons.append("SELECTION_VALIDATION_TRADES_BELOW_MINIMUM")
    if (
        selection_walk_trades is None
        or selection_walk_trades < settings.rl_min_walk_forward_trades
    ):
        reasons.append("SELECTION_WALK_FORWARD_TRADES_BELOW_MINIMUM")
    if (
        minimum_fold_trades is None
        or minimum_fold_trades < settings.rl_min_walk_forward_trades_per_fold
    ):
        reasons.append("SELECTION_WALK_FORWARD_FOLD_TRADES_BELOW_MINIMUM")
    if (
        mean_exposure is None
        or mean_exposure < settings.rl_min_walk_forward_mean_exposure
    ):
        reasons.append("SELECTION_WALK_FORWARD_EXPOSURE_BELOW_MINIMUM")
    if (
        median_return is None
        or median_return <= settings.rl_min_walk_forward_median_return
    ):
        reasons.append("SELECTION_WALK_FORWARD_MEDIAN_RETURN_NOT_ABOVE_MINIMUM")
    if (
        worst_return is None
        or worst_return < settings.rl_min_walk_forward_worst_return
    ):
        reasons.append("SELECTION_WALK_FORWARD_WORST_RETURN_BELOW_MINIMUM")

    locked_return = _finite_metric(metrics, "locked_holdout_total_return")
    locked_sharpe = _finite_metric(metrics, "locked_holdout_mean_sharpe")
    locked_drawdown = _finite_metric(metrics, "locked_holdout_max_drawdown")
    locked_trades = _finite_metric(metrics, "locked_holdout_number_of_trades")
    locked_stress_return = _finite_metric(
        metrics,
        "locked_holdout_stress_total_return",
    )
    locked_stress_drawdown = _finite_metric(
        metrics,
        "locked_holdout_stress_max_drawdown",
    )
    locked_stress_trades = _finite_metric(
        metrics,
        "locked_holdout_stress_number_of_trades",
    )
    if locked_return is None:
        reasons.append("MISSING_OR_INVALID_LOCKED_HOLDOUT_RETURN")
    elif locked_return <= settings.rl_min_validation_return:
        reasons.append("LOCKED_HOLDOUT_RETURN_NOT_ABOVE_MINIMUM")
    if locked_sharpe is None:
        reasons.append("MISSING_OR_INVALID_LOCKED_HOLDOUT_SHARPE")
    elif locked_sharpe <= settings.rl_min_walk_forward_sharpe:
        reasons.append("LOCKED_HOLDOUT_SHARPE_NOT_ABOVE_MINIMUM")
    if locked_trades is None or locked_trades < settings.rl_min_validation_trades:
        reasons.append("LOCKED_HOLDOUT_TRADES_BELOW_MINIMUM")
    if locked_stress_return is None:
        reasons.append("MISSING_OR_INVALID_LOCKED_HOLDOUT_STRESS_RETURN")
    elif locked_stress_return <= settings.rl_min_stress_cost_return:
        reasons.append("LOCKED_HOLDOUT_STRESS_RETURN_NOT_ABOVE_MINIMUM")
    if (
        locked_stress_trades is None
        or locked_stress_trades < settings.rl_min_validation_trades
    ):
        reasons.append("LOCKED_HOLDOUT_STRESS_TRADES_BELOW_MINIMUM")

    drawdowns = (
        selection_drawdown,
        selection_walk_drawdown,
        locked_drawdown,
        locked_stress_drawdown,
    )
    if any(value is None for value in drawdowns):
        reasons.append("MISSING_OR_INVALID_PARTITION_DRAWDOWN")
    elif max(value for value in drawdowns if value is not None) > settings.rl_max_quality_drawdown:
        reasons.append("MAX_DRAWDOWN_EXCEEDS_LIMIT")

    return PolicyQualityGateResult(
        passed=not reasons,
        rejection_reasons=tuple(reasons),
        thresholds=thresholds,
    )
