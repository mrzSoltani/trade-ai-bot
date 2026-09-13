from __future__ import annotations

import unittest

import numpy as np

from app.config import Settings
from app.schemas import TrainRequest
from app.train import (
    Dataset,
    RESEARCH_ONLY_MODEL_TYPES,
    _evaluate_stressed_costs,
    _exit_policy_replay_metrics,
    _quality_gate,
    _validate_and_order,
)


class ExitPolicyReplayTests(unittest.TestCase):
    def test_replay_executes_only_first_exit_per_position(self) -> None:
        metrics = _exit_policy_replay_metrics(
            "test",
            np.asarray([-1, 1, 1, -1, -1, 1]),
            np.asarray([0.0, 0.4, -9.0, 0.0, 0.0, -0.2]),
            ["p1", "p1", "p1", "p2", "p2", "p2"],
            np.zeros(6),
        )
        self.assertEqual(metrics["test_exit_group_count"], 2.0)
        self.assertEqual(metrics["test_exit_action_count"], 2.0)
        self.assertAlmostEqual(metrics["test_exit_total_improvement_r"], 0.2)
        self.assertAlmostEqual(metrics["test_exit_mean_acted_improvement_r"], 0.1)
        self.assertEqual(metrics["test_exit_harmful_action_rate"], 0.5)

    def test_exit_request_requires_explicit_position_groups(self) -> None:
        request = TrainRequest(
            run_id="exit-test",
            model_type="exit_decision_model",
            training_symbol="EURUSD",
            features=[[0.0], [1.0]],
            labels=[-1, 1],
            timestamps=["2025-01-01T00:00:00Z", "2025-01-02T00:00:00Z"],
            symbols=["EURUSD", "EURUSD"],
            observation_ids=["o1", "o2"],
            returns=[0.0, 0.1],
            transaction_costs=[0.0, 0.0],
            feature_names=["x"],
            validation_mode="purged_walk_forward",
        )
        with self.assertRaisesRegex(ValueError, "EXIT_POLICY_GROUP_IDS_REQUIRED"):
            _validate_and_order(request)

    def test_exit_policy_never_pools_instruments(self) -> None:
        request = TrainRequest(
            run_id="exit-pooled-symbols",
            model_type="exit_decision_model",
            training_symbol="EURUSD",
            features=[[0.0], [1.0]],
            labels=[-1, 1],
            timestamps=["2025-01-01T00:00:00Z", "2025-01-02T00:00:00Z"],
            symbols=["EURUSD", "XAUUSD"],
            observation_ids=["o1", "o2"],
            group_ids=["p1", "p2"],
            state_timestamps=["2024-12-31T23:59:00Z", "2025-01-01T23:59:00Z"],
            returns=[0.0, 0.1],
            transaction_costs=[0.0, 0.0],
            feature_names=["x"],
            validation_mode="purged_walk_forward",
        )
        with self.assertRaisesRegex(
            ValueError,
            "EXIT_POLICY_POOLED_SYMBOL_TRAINING_FORBIDDEN",
        ):
            _validate_and_order(request)

    def test_exit_stress_applies_only_incremental_execution_cost(self) -> None:
        class AlwaysExit:
            classes_ = np.asarray([0, 1])

            @staticmethod
            def predict_proba(features: np.ndarray) -> np.ndarray:
                return np.tile(np.asarray([[.1, .9]]), (len(features), 1))

        dataset = Dataset(
            features=np.asarray([[.10], [.10], [.10], [.10]]),
            labels=np.asarray([-1, 1, -1, 1]),
            encoded_labels=np.asarray([0, 1, 0, 1]),
            label_classes=np.asarray([-1, 1]),
            timestamps=["2025-01-01T00:00:00Z"] * 4,
            symbols=["EURUSD"] * 4,
            returns=np.asarray([.20, -9.0, .15, -9.0]),
            transaction_costs=np.zeros(4),
            feature_names=["execution_cost_r"],
            group_ids=["p1", "p1", "p2", "p2"],
        )
        metrics = _evaluate_stressed_costs(
            AlwaysExit(),
            dataset,
            slice(0, 4),
            0.0,
            .5,
            2.0,
            "stress_test_2x",
        )
        self.assertAlmostEqual(
            metrics["stress_test_2x_exit_mean_acted_improvement_r"],
            .075,
        )

    def test_group_lineage_is_ordered_with_rows(self) -> None:
        request = TrainRequest(
            run_id="exit-test-groups",
            model_type="exit_decision_model",
            training_symbol="EURUSD",
            features=[[2.0], [1.0], [3.0]],
            labels=[1, -1, 1],
            timestamps=[
                "2025-01-02T00:00:00Z",
                "2025-01-01T00:00:00Z",
                "2025-01-03T00:00:00Z",
            ],
            symbols=["EURUSD"] * 3,
            observation_ids=["o2", "o1", "o3"],
            group_ids=["p2", "p1", "p3"],
            state_timestamps=[
                "2025-01-01T23:59:00Z",
                "2024-12-31T23:59:00Z",
                "2025-01-02T23:59:00Z",
            ],
            returns=[0.2, 0.1, 0.3],
            transaction_costs=[0.0] * 3,
            feature_names=["x"],
            validation_mode="purged_walk_forward",
        )
        dataset = _validate_and_order(request)
        self.assertEqual(dataset.group_ids, ["p1", "p2", "p3"])
        self.assertEqual(dataset.sample_weights.tolist(), [1.0, 1.0, 1.0])

    def test_exit_rows_are_weighted_equally_per_position(self) -> None:
        request = TrainRequest(
            run_id="exit-test-weights",
            model_type="exit_decision_model",
            training_symbol="EURUSD",
            features=[[0.0], [1.0], [2.0], [3.0]],
            labels=[-1, 1, -1, 1],
            timestamps=[
                "2025-01-01T00:10:00Z",
                "2025-01-01T00:10:00Z",
                "2025-01-01T00:20:00Z",
                "2025-01-01T00:20:00Z",
            ],
            symbols=["EURUSD"] * 4,
            observation_ids=["o1", "o2", "o3", "o4"],
            group_ids=["long", "long", "short", "short"],
            state_timestamps=[
                "2025-01-01T00:01:00Z",
                "2025-01-01T00:02:00Z",
                "2025-01-01T00:11:00Z",
                "2025-01-01T00:12:00Z",
            ],
            returns=[0.0] * 4,
            transaction_costs=[0.0] * 4,
            feature_names=["x"],
            validation_mode="purged_walk_forward",
        )
        dataset = _validate_and_order(request)
        self.assertAlmostEqual(sum(dataset.sample_weights[:2]), 2.0)
        self.assertAlmostEqual(sum(dataset.sample_weights[2:]), 2.0)

    def test_exit_quality_gate_uses_position_replay_metrics(self) -> None:
        dataset = Dataset(
            features=np.zeros((80, 1)),
            labels=np.resize(np.asarray([-1, 1]), 80),
            encoded_labels=np.resize(np.asarray([0, 1]), 80),
            label_classes=np.asarray([-1, 1]),
            timestamps=["2025-01-01T00:00:00Z"] * 80,
            symbols=["EURUSD"] * 80,
            returns=np.zeros(80),
            transaction_costs=np.zeros(80),
            feature_names=["x"],
            group_ids=[f"p{index}" for index in range(80)],
            training_symbol="EURUSD",
        )
        metrics = {
            "walk_forward_leakage_guard_passed": 1.0,
            "walk_forward_fold_count": 8.0,
            "walk_forward_seed_count": 8.0,
            "locked_holdout_used_for_selection": 0.0,
            "validation_oos_exit_group_count": 30.0,
            "validation_oos_exit_action_count": 15.0,
            "validation_oos_exit_mean_acted_improvement_r": .08,
            "validation_oos_exit_mean_improvement_r_lower_95": .02,
            "validation_oos_exit_median_acted_improvement_r": .05,
            "validation_oos_exit_worst_decile_mean_r": -.10,
            "validation_oos_exit_harmful_action_rate_upper_95": .40,
            "validation_roc_auc": .61,
            "test_exit_group_count": 25.0,
            "test_exit_action_count": 12.0,
            "test_exit_mean_acted_improvement_r": .06,
            "test_exit_mean_improvement_r_lower_95": .015,
            "test_exit_median_acted_improvement_r": .04,
            "test_exit_worst_decile_mean_r": -.12,
            "test_exit_harmful_action_rate_upper_95": .42,
            "test_roc_auc": .60,
            "stress_test_exit_mean_acted_improvement_r": .03,
            "stress_test_exit_mean_improvement_r_lower_95": .005,
            "stress_test_2x_exit_mean_acted_improvement_r": .02,
            "stress_test_2x_exit_mean_improvement_r_lower_95": .003,
            # These generic directional metrics are intentionally terrible;
            # an exit policy must never be gated as a sequence of short trades.
            "validation_oos_net_return_proxy": -99.0,
            "test_net_return_proxy": -99.0,
        }
        passed, reasons = _quality_gate(
            metrics,
            dataset,
            Settings(),
            "exit_decision_model",
        )
        self.assertTrue(passed, reasons)
        self.assertIn("exit_decision_model", RESEARCH_ONLY_MODEL_TYPES)


if __name__ == "__main__":
    unittest.main()
