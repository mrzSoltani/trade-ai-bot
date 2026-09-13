import sys
from pathlib import Path
import unittest

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

from app.config import Settings
from app.quality_gate import evaluate_policy_quality


def settings() -> Settings:
    return Settings(
        _env_file=None,
        rl_min_validation_return=0.0,
        rl_min_walk_forward_return=0.0,
        rl_min_walk_forward_sharpe=0.0,
        rl_max_quality_drawdown=0.15,
        rl_stress_cost_multiplier=1.5,
        rl_min_stress_cost_return=0.0,
    )


def passing_metrics() -> dict[str, float]:
    return {
        "temporal_split_contract_valid": 1.0,
        "locked_holdout_evaluated": 1.0,
        "locked_holdout_samples": 500.0,
        "locked_holdout_transitions": 490.0,
        "selection_validation_total_return": 0.01,
        "selection_validation_max_drawdown": 0.03,
        "selection_validation_number_of_trades": 40.0,
        "selection_walk_forward_mean_return": 0.005,
        "selection_walk_forward_mean_sharpe": 0.8,
        "selection_walk_forward_max_drawdown": 0.04,
        "selection_walk_forward_folds": 3.0,
        "selection_walk_forward_number_of_trades": 75.0,
        "selection_walk_forward_minimum_fold_trades": 12.0,
        "selection_walk_forward_mean_exposure": 0.25,
        "selection_walk_forward_median_return": 0.004,
        "selection_walk_forward_worst_return": -0.01,
        "locked_holdout_total_return": 0.008,
        "locked_holdout_mean_sharpe": 0.7,
        "locked_holdout_max_drawdown": 0.05,
        "locked_holdout_number_of_trades": 45.0,
        "locked_holdout_stress_total_return": 0.002,
        "locked_holdout_stress_max_drawdown": 0.06,
        "locked_holdout_stress_number_of_trades": 45.0,
    }


class PolicyQualityGateTests(unittest.TestCase):
    def test_positive_independent_evidence_passes(self) -> None:
        result = evaluate_policy_quality(passing_metrics(), settings())
        self.assertTrue(result.passed)
        self.assertEqual(result.rejection_reasons, ())

    def test_legacy_tail_metrics_fail_closed_without_locked_evidence(self) -> None:
        legacy = {
            "validation_total_return": 0.5,
            "validation_max_drawdown": 0.01,
            "validation_number_of_trades": 500.0,
            "walk_forward_mean_return": 0.5,
            "walk_forward_mean_sharpe": 5.0,
            "walk_forward_max_drawdown": 0.01,
            "walk_forward_folds": 10.0,
            "walk_forward_number_of_trades": 500.0,
            "walk_forward_minimum_fold_trades": 50.0,
            "walk_forward_mean_exposure": 0.5,
            "walk_forward_median_return": 0.5,
            "walk_forward_worst_return": 0.4,
            "stress_cost_total_return": 0.4,
        }
        result = evaluate_policy_quality(legacy, settings())
        self.assertFalse(result.passed)
        self.assertIn(
            "TEMPORAL_SPLIT_CONTRACT_NOT_PROVEN",
            result.rejection_reasons,
        )
        self.assertIn(
            "LOCKED_HOLDOUT_EVALUATION_NOT_PROVEN",
            result.rejection_reasons,
        )
        self.assertIn(
            "MISSING_OR_INVALID_LOCKED_HOLDOUT_RETURN",
            result.rejection_reasons,
        )

    def test_nonpositive_selection_return_is_rejected(self) -> None:
        metrics = passing_metrics()
        metrics["selection_validation_total_return"] = -0.001
        result = evaluate_policy_quality(metrics, settings())
        self.assertFalse(result.passed)
        self.assertIn(
            "SELECTION_VALIDATION_RETURN_NOT_ABOVE_MINIMUM",
            result.rejection_reasons,
        )

    def test_locked_return_and_sharpe_are_mandatory(self) -> None:
        metrics = passing_metrics()
        metrics["locked_holdout_total_return"] = 0.0
        metrics["locked_holdout_mean_sharpe"] = -0.1
        result = evaluate_policy_quality(metrics, settings())
        self.assertFalse(result.passed)
        self.assertIn(
            "LOCKED_HOLDOUT_RETURN_NOT_ABOVE_MINIMUM",
            result.rejection_reasons,
        )
        self.assertIn(
            "LOCKED_HOLDOUT_SHARPE_NOT_ABOVE_MINIMUM",
            result.rejection_reasons,
        )

    def test_stress_must_be_locked_and_positive(self) -> None:
        metrics = passing_metrics()
        metrics["locked_holdout_stress_total_return"] = 0.0
        result = evaluate_policy_quality(metrics, settings())
        self.assertFalse(result.passed)
        self.assertIn(
            "LOCKED_HOLDOUT_STRESS_RETURN_NOT_ABOVE_MINIMUM",
            result.rejection_reasons,
        )

    def test_every_partition_drawdown_is_required_and_bounded(self) -> None:
        metrics = passing_metrics()
        metrics["locked_holdout_stress_max_drawdown"] = 0.16
        result = evaluate_policy_quality(metrics, settings())
        self.assertFalse(result.passed)
        self.assertIn("MAX_DRAWDOWN_EXCEEDS_LIMIT", result.rejection_reasons)
        del metrics["locked_holdout_max_drawdown"]
        result = evaluate_policy_quality(metrics, settings())
        self.assertIn(
            "MISSING_OR_INVALID_PARTITION_DRAWDOWN",
            result.rejection_reasons,
        )

    def test_missing_or_nonfinite_metrics_fail_closed(self) -> None:
        metrics = passing_metrics()
        del metrics["selection_walk_forward_mean_return"]
        metrics["locked_holdout_total_return"] = float("nan")
        result = evaluate_policy_quality(metrics, settings())
        self.assertFalse(result.passed)
        self.assertIn(
            "MISSING_OR_INVALID_SELECTION_WALK_FORWARD_RETURN",
            result.rejection_reasons,
        )
        self.assertIn(
            "MISSING_OR_INVALID_LOCKED_HOLDOUT_RETURN",
            result.rejection_reasons,
        )

    def test_low_activity_cannot_pass(self) -> None:
        metrics = passing_metrics()
        metrics["selection_validation_number_of_trades"] = 2.0
        metrics["locked_holdout_number_of_trades"] = 2.0
        metrics["locked_holdout_stress_number_of_trades"] = 2.0
        result = evaluate_policy_quality(metrics, settings())
        self.assertFalse(result.passed)
        self.assertIn(
            "SELECTION_VALIDATION_TRADES_BELOW_MINIMUM",
            result.rejection_reasons,
        )
        self.assertIn(
            "LOCKED_HOLDOUT_TRADES_BELOW_MINIMUM",
            result.rejection_reasons,
        )

    def test_negative_threshold_cannot_disable_safety_gate(self) -> None:
        with self.assertRaises(ValueError):
            Settings(
                _env_file=None,
                rl_min_validation_return=-1.0,
            )


if __name__ == "__main__":
    unittest.main()
