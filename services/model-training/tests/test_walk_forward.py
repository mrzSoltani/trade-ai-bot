from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta, timezone

import joblib
import numpy as np

from app.config import Settings
from app.schemas import TrainRequest
from app.train import (
    SIGNED_DIRECTION_THRESHOLD_CONTRACT,
    Dataset,
    EvaluationTrace,
    _quality_gate,
    _effective_embargo_groups,
    _feature_selection_stability,
    _minimum_label_complete_training_groups,
    _normalized_feature_importance,
    _stitched_oos_validation_metrics,
    _validate_and_order,
    train,
)
from app.walk_forward import build_walk_forward_plan


def _timestamps(count: int, symbols_per_timestamp: int = 1) -> list[str]:
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    return [
        (start + timedelta(minutes=index)).isoformat().replace("+00:00", "Z")
        for index in range(count)
        for _ in range(symbols_per_timestamp)
    ]


class FeatureSelectionStabilityTests(unittest.TestCase):
    def test_native_importance_is_normalized_and_repeatability_is_ranked(self) -> None:
        model = type(
            "NativeImportanceModel",
            (),
            {"feature_importances_": np.asarray([3.0, 0.0, 1.0])},
        )()
        importance = _normalized_feature_importance(model, 3)

        self.assertIsNotNone(importance)
        np.testing.assert_allclose(importance, [0.75, 0.0, 0.25])
        summary = _feature_selection_stability(
            [
                {"fold": 0, "seed": 41, "importance": importance},
                {
                    "fold": 1,
                    "seed": 43,
                    "importance": np.asarray([0.6, 0.0, 0.4]),
                },
            ],
            ["momentum", "noise", "volume"],
        )

        self.assertTrue(summary["available"])
        self.assertEqual(summary["independent_fold_count"], 2)
        self.assertEqual(summary["seed_count"], 2)
        self.assertEqual(summary["features"][0]["name"], "momentum")
        noise = next(
            feature
            for feature in summary["features"]
            if feature["name"] == "noise"
        )
        self.assertEqual(noise["selection_frequency"], 0.0)
        self.assertEqual(summary["weight_application"], "none_report_only")

    def test_malformed_importance_fails_closed(self) -> None:
        model = type(
            "WrongWidthModel",
            (),
            {"feature_importances_": np.asarray([1.0, 2.0])},
        )()
        self.assertIsNone(_normalized_feature_importance(model, 3))
        summary = _feature_selection_stability([], ["a", "b"])
        self.assertFalse(summary["available"])


class WalkForwardPlanTests(unittest.TestCase):
    def test_tabular_embargo_cannot_be_shorter_than_label_horizon(self) -> None:
        dataset = Dataset(
            features=np.zeros((10, 1), dtype=np.float64),
            labels=np.zeros(10, dtype=np.int8),
            encoded_labels=np.ones(10, dtype=np.int32),
            label_classes=np.asarray([-1, 0, 1]),
            timestamps=_timestamps(10),
            symbols=["EURUSD"] * 10,
            returns=np.zeros(10, dtype=np.float64),
            transaction_costs=np.zeros(10, dtype=np.float64),
            feature_names=["x"],
            holding_period_minutes=30,
        )
        request = TrainRequest(
            run_id="embargo-contract",
            model_type="unified_market_30m",
            algorithm="logistic_regression",
            features=[[0.0]] * 10,
            labels=[0] * 10,
            timestamps=_timestamps(10),
            embargo_bars=2,
        )
        self.assertEqual(
            _effective_embargo_groups(request, dataset, Settings()),
            30,
        )

    def test_timestamp_groups_never_cross_boundaries(self) -> None:
        timestamps = _timestamps(180, symbols_per_timestamp=2)
        plan = build_walk_forward_plan(
            timestamps,
            fold_count=3,
            holdout_fraction=0.15,
            purge_groups=2,
            embargo_groups=1,
            window_mode="expanding",
        )
        self.assertEqual(len(plan.folds), 3)
        for fold in plan.folds:
            self.assertLessEqual(fold.train.stop, fold.purge.start)
            self.assertLessEqual(fold.purge.stop, fold.calibration.start)
            self.assertLessEqual(fold.calibration.stop, fold.embargo.start)
            self.assertLessEqual(fold.embargo.stop, fold.validation.start)
            self.assertEqual(fold.train.stop % 2, 0)
            self.assertEqual(fold.validation.start % 2, 0)
            self.assertEqual(fold.validation.stop % 2, 0)
        self.assertLessEqual(plan.development.stop, plan.holdout_purge.start)
        self.assertLessEqual(plan.holdout_purge.stop, plan.holdout_embargo.start)
        self.assertLessEqual(plan.holdout_embargo.stop, plan.locked_holdout.start)

    def test_rolling_window_is_bounded(self) -> None:
        plan = build_walk_forward_plan(
            _timestamps(220),
            fold_count=3,
            holdout_fraction=0.15,
            purge_groups=2,
            embargo_groups=2,
            window_mode="rolling",
            rolling_train_groups=40,
        )
        self.assertTrue(all(fold.train.sample_count <= 40 for fold in plan.folds))
        self.assertGreater(plan.folds[-1].train.start, 0)
        self.assertEqual(plan.final_training.sample_count, 40)

    def test_too_few_groups_fails_closed(self) -> None:
        with self.assertRaisesRegex(
            ValueError,
            "INSUFFICIENT_TIMESTAMP_GROUPS_FOR_WALK_FORWARD",
        ):
            build_walk_forward_plan(
                _timestamps(12),
                fold_count=3,
                holdout_fraction=0.2,
                purge_groups=2,
                embargo_groups=2,
                window_mode="expanding",
            )

    def test_large_sequence_gaps_are_reserved_before_window_sizing(self) -> None:
        plan = build_walk_forward_plan(
            _timestamps(2_200),
            fold_count=3,
            holdout_fraction=0.15,
            purge_groups=93,
            embargo_groups=93,
            window_mode="expanding",
        )

        self.assertEqual(plan.folds[0].train.sample_count, 286)
        self.assertTrue(
            all(fold.purge.sample_count == 93 for fold in plan.folds)
        )
        self.assertTrue(
            all(fold.embargo.sample_count == 93 for fold in plan.folds)
        )
        self.assertTrue(
            all(fold.calibration.sample_count == 140 for fold in plan.folds)
        )
        self.assertTrue(
            all(fold.validation.sample_count == 140 for fold in plan.folds)
        )
        self.assertEqual(plan.locked_holdout.sample_count, 330)

    def test_rare_class_extends_only_the_causal_initial_training_prefix(self) -> None:
        timestamps = _timestamps(2_200)
        plan = build_walk_forward_plan(
            timestamps,
            fold_count=3,
            holdout_fraction=0.15,
            purge_groups=93,
            embargo_groups=93,
            window_mode="expanding",
            minimum_initial_train_groups=700,
        )

        self.assertGreaterEqual(plan.folds[0].train.sample_count, 700)
        self.assertEqual(plan.locked_holdout.sample_count, 330)
        self.assertTrue(
            all(fold.purge.sample_count == 93 for fold in plan.folds)
        )
        self.assertTrue(
            all(fold.embargo.sample_count == 93 for fold in plan.folds)
        )
        self.assertTrue(
            all(fold.calibration.sample_count > 0 for fold in plan.folds)
        )
        self.assertTrue(
            all(fold.validation.sample_count > 0 for fold in plan.folds)
        )

    def test_impossible_label_complete_prefix_fails_without_touching_holdout(self) -> None:
        with self.assertRaisesRegex(
            ValueError,
            "INSUFFICIENT_GROUPS_AFTER_LABEL_COMPLETE_TRAINING_PREFIX",
        ):
            build_walk_forward_plan(
                _timestamps(500),
                fold_count=3,
                holdout_fraction=0.15,
                purge_groups=30,
                embargo_groups=30,
                window_mode="expanding",
                minimum_initial_train_groups=300,
            )


class LabelCompleteTrainingPrefixTests(unittest.TestCase):
    def test_prefix_ends_at_the_first_group_containing_every_class(self) -> None:
        timestamps = _timestamps(6, symbols_per_timestamp=2)
        labels = np.asarray([1, 1, 1, 1, 0, 1, 1, 1, 2, 1, 1, 1])

        groups = _minimum_label_complete_training_groups(
            timestamps,
            labels,
            np.asarray([0, 1, 2]),
        )

        self.assertEqual(groups, 5)

    def test_prefix_does_not_invent_a_missing_class(self) -> None:
        with self.assertRaisesRegex(ValueError, "DATASET_MISSING_LABEL_CLASS"):
            _minimum_label_complete_training_groups(
                _timestamps(6),
                np.asarray([0, 1, 1, 0, 1, 0]),
                np.asarray([0, 1, 2]),
            )


class StitchedOutOfSampleMetricTests(unittest.TestCase):
    @staticmethod
    def _dataset(count: int = 10) -> Dataset:
        return Dataset(
            features=np.zeros((count, 1), dtype=np.float64),
            labels=np.ones(count, dtype=np.int8),
            encoded_labels=np.full(count, 2, dtype=np.int32),
            label_classes=np.asarray([-1, 0, 1]),
            timestamps=_timestamps(count),
            symbols=["EURUSD"] * count,
            returns=np.zeros(count, dtype=np.float64),
            transaction_costs=np.zeros(count, dtype=np.float64),
            feature_names=["x"],
            returns_long=np.full(count, 0.01, dtype=np.float64),
            returns_short=np.full(count, -0.01, dtype=np.float64),
            holding_period_minutes=5,
        )

    @staticmethod
    def _trace(start: int, stop: int, prediction: int = 2) -> EvaluationTrace:
        sample_count = stop - start
        probabilities = np.zeros((sample_count, 3), dtype=np.float64)
        probabilities[:, prediction] = 1.0
        return EvaluationTrace(
            sample_indices=np.arange(start, stop, dtype=np.int64),
            predicted_encoded=np.full(
                sample_count,
                prediction,
                dtype=np.int64,
            ),
            probabilities=probabilities,
            model_classes=np.asarray([0, 1, 2], dtype=np.int64),
        )

    def test_seed_replicates_do_not_multiply_oos_evidence_or_trades(self) -> None:
        dataset = self._dataset()
        traces = [self._trace(0, 6), self._trace(6, 10)]
        one_seed, one_seed_results = _stitched_oos_validation_metrics(
            {7: traces},
            dataset,
            0.0,
        )
        three_seeds, three_seed_results = _stitched_oos_validation_metrics(
            {7: traces, 11: traces, 19: traces},
            dataset,
            0.0,
        )

        self.assertEqual(one_seed["validation_oos_unique_samples"], 10.0)
        self.assertEqual(three_seeds["validation_oos_unique_samples"], 10.0)
        self.assertEqual(one_seed["validation_oos_active_trade_count"], 2.0)
        self.assertEqual(three_seeds["validation_oos_active_trade_count"], 2.0)
        self.assertEqual(
            one_seed["validation_oos_net_return_proxy"],
            three_seeds["validation_oos_net_return_proxy"],
        )
        self.assertEqual(
            three_seeds["validation_active_trade_count"],
            three_seeds["validation_oos_active_trade_count"],
        )
        self.assertEqual(len(one_seed_results), 1)
        self.assertEqual(len(three_seed_results), 3)

    def test_seed_paths_are_aggregated_by_median_not_sum(self) -> None:
        directional = [self._trace(0, 6), self._trace(6, 10)]
        no_trade = [
            self._trace(0, 6, prediction=1),
            self._trace(6, 10, prediction=1),
        ]
        metrics, _ = _stitched_oos_validation_metrics(
            {7: directional, 11: no_trade, 19: directional},
            self._dataset(),
            0.0,
        )
        self.assertEqual(metrics["validation_oos_active_trade_count"], 2.0)
        self.assertEqual(
            metrics["validation_oos_active_trade_count_seed_worst"],
            0.0,
        )
        self.assertEqual(
            metrics["validation_oos_active_trade_count_seed_best"],
            2.0,
        )

    def test_stitched_path_applies_de_overlap_across_fold_boundaries(self) -> None:
        metrics, _ = _stitched_oos_validation_metrics(
            {7: [self._trace(0, 6), self._trace(6, 10)]},
            self._dataset(),
            0.0,
        )
        # A per-fold reset would count index 6 as a third trade. The stitched
        # path correctly keeps the five-minute occupancy opened at index 5.
        self.assertEqual(metrics["validation_oos_active_trade_count"], 2.0)
        self.assertAlmostEqual(
            metrics["validation_oos_net_return_proxy"],
            (1.01**2) - 1,
        )

    def test_overlap_or_seed_coverage_mismatch_fails_closed(self) -> None:
        dataset = self._dataset()
        with self.assertRaisesRegex(
            ValueError,
            "WALK_FORWARD_OOS_INDEX_OVERLAP",
        ):
            _stitched_oos_validation_metrics(
                {7: [self._trace(0, 6), self._trace(5, 10)]},
                dataset,
                0.0,
            )
        with self.assertRaisesRegex(
            ValueError,
            "WALK_FORWARD_OOS_SEED_COVERAGE_MISMATCH",
        ):
            _stitched_oos_validation_metrics(
                {
                    7: [self._trace(0, 10)],
                    11: [self._trace(0, 9)],
                },
                dataset,
                0.0,
            )

    def test_no_trade_stitched_metrics_remain_finite(self) -> None:
        metrics, _ = _stitched_oos_validation_metrics(
            {7: [self._trace(0, 10, prediction=1)]},
            self._dataset(),
            0.0,
        )
        self.assertEqual(metrics["validation_oos_active_trade_count"], 0.0)
        self.assertTrue(all(np.isfinite(value) for value in metrics.values()))


class WalkForwardLeakageTests(unittest.TestCase):
    @staticmethod
    def _request(features: list[list[float]], timestamps: list[str]) -> TrainRequest:
        count = len(features)
        labels = [(-1, 0, 1)[index % 3] for index in range(count)]
        returns = [
            (0.001 if label == 1 else -0.001 if label == -1 else 0.0)
            for label in labels
        ]
        return TrainRequest(
            run_id="walk-forward-test",
            model_type="technical_direction_model",
            algorithm="logistic_regression",
            features=features,
            labels=labels,
            timestamps=timestamps,
            symbols=["EURUSD"] * count,
            returns=returns,
            transaction_costs=[0.00001] * count,
            feature_names=["x", "cycle"],
            validation_mode="purged_walk_forward",
            walk_forward_folds=2,
            walk_forward_seeds=[7, 11],
            purge_bars=2,
            embargo_bars=1,
            locked_holdout_fraction=0.15,
            transaction_cost_bps=0,
        )

    @staticmethod
    def _settings(artifact_dir: str) -> Settings:
        return Settings(
            model_artifacts_dir=artifact_dir,
            model_min_training_samples=50,
            model_walk_forward_folds=2,
            model_walk_forward_min_seeds=2,
            model_min_validation_active_trades=1,
            model_min_test_active_trades=1,
            model_require_positive_validation_return=False,
            model_require_positive_test_return=False,
            model_min_test_roc_auc=0.0,
            model_min_validation_directional_hit_rate=0.0,
            model_min_test_directional_hit_rate=0.0,
            model_min_test_sharpe=-100.0,
            model_min_stress_test_return=-1.0,
            model_require_outperform_trend_baseline=False,
        )

    def test_future_holdout_mutation_cannot_change_fit_or_threshold(self) -> None:
        count = 180
        timestamps = _timestamps(count)
        base = [
            [float(np.sin(index / 7)), float(index % 5)]
            for index in range(count)
        ]
        mutated = [row[:] for row in base]
        # The locked holdout is the final 15%; mutate only that future tail.
        for index in range(count - 27, count):
            mutated[index] = [10_000.0 + index, -10_000.0 - index]

        with tempfile.TemporaryDirectory() as directory:
            first = train(
                self._request(base, timestamps),
                self._settings(directory),
            )
            second_request = self._request(mutated, timestamps)
            second_request.run_id = "walk-forward-mutated-holdout"
            second = train(second_request, self._settings(directory))
            first_artifact = joblib.load(first.artifact_path)
            second_artifact = joblib.load(second.artifact_path)

        first_pipeline = first_artifact["model"]
        second_pipeline = second_artifact["model"]
        np.testing.assert_allclose(
            first_pipeline.named_steps["scale"].mean_,
            second_pipeline.named_steps["scale"].mean_,
        )
        np.testing.assert_allclose(
            first_pipeline.named_steps["classifier"].coef_,
            second_pipeline.named_steps["classifier"].coef_,
        )
        self.assertEqual(
            first.metrics["decision_threshold"],
            second.metrics["decision_threshold"],
        )
        self.assertEqual(
            first_artifact["decision_threshold_contract"],
            SIGNED_DIRECTION_THRESHOLD_CONTRACT,
        )
        self.assertEqual(
            first.metrics["validation_balanced_accuracy"],
            second.metrics["validation_balanced_accuracy"],
        )
        self.assertEqual(
            first.metrics["validation_oos_net_return_proxy"],
            second.metrics["validation_oos_net_return_proxy"],
        )
        self.assertEqual(
            first.metrics["validation_oos_active_trade_count"],
            second.metrics["validation_oos_active_trade_count"],
        )
        self.assertNotEqual(
            first.metadata["split"]["locked_holdout"]["fingerprint_sha256"],
            second.metadata["split"]["locked_holdout"]["fingerprint_sha256"],
        )
        self.assertEqual(first.metrics["locked_holdout_used_for_selection"], 0.0)
        self.assertEqual(first.metrics["walk_forward_fold_count"], 2.0)
        self.assertEqual(first.metrics["walk_forward_seed_count"], 2.0)
        self.assertEqual(
            len(first.metadata["evaluation"]["fold_seed_results"]),
            4,
        )
        self.assertEqual(len(first.metadata["evaluation"]["fold_results"]), 2)
        self.assertEqual(len(first.metadata["evaluation"]["seed_results"]), 2)
        self.assertEqual(
            len(first.metadata["evaluation"]["stitched_oos_seed_results"]),
            2,
        )
        self.assertEqual(
            first.metrics["validation_oos_unique_samples"],
            first.metrics["validation_samples"],
        )
        self.assertEqual(
            first.metadata["evaluation"]["validation_metric_source"],
            "chronologically_stitched_disjoint_fold_validation_windows",
        )
        self.assertEqual(
            first.metadata["evaluation"]["stitched_oos"][
                "unique_sample_count"
            ],
            int(first.metrics["validation_oos_unique_samples"]),
        )
        self.assertTrue(
            first.metadata["evaluation"]["stitched_oos"][
                "fold_windows_disjoint"
            ]
        )
        self.assertFalse(
            first.metadata["evaluation"]["validation_evidence_semantics"][
                "seed_paths_add_evidence"
            ]
        )
        latest_validation_end = max(
            fold["validation"]["end_timestamp"]
            for fold in first.metadata["split"]["folds"]
        )
        self.assertLess(
            latest_validation_end,
            first.metadata["split"]["locked_holdout"]["start_timestamp"],
        )
        self.assertTrue(
            all(np.isfinite(value) for value in first.metrics.values())
        )

    def test_naive_timestamp_fails_closed(self) -> None:
        request = TrainRequest(
            run_id="naive-time",
            model_type="technical_direction_model",
            features=[[0.0], [1.0]],
            labels=[-1, 1],
            timestamps=["2025-01-01T00:00:00", "2025-01-01T00:01:00"],
        )
        with self.assertRaisesRegex(
            ValueError,
            "TIMEZONE_AWARE_TIMESTAMPS_REQUIRED",
        ):
            _validate_and_order(request)

    def test_duplicate_timestamp_symbol_fails_closed(self) -> None:
        request = TrainRequest(
            run_id="duplicate",
            model_type="technical_direction_model",
            features=[[0.0], [1.0]],
            labels=[-1, 1],
            timestamps=["2025-01-01T00:00:00Z"] * 2,
            symbols=["EURUSD", "eurusd"],
        )
        with self.assertRaisesRegex(
            ValueError,
            "DUPLICATE_TIMESTAMP_SYMBOL_OBSERVATION",
        ):
            _validate_and_order(request)

    def test_distinct_observation_ids_allow_one_trade_to_share_label_time(self) -> None:
        request = TrainRequest(
            run_id="grouped-exit-observations",
            model_type="exit_decision_model",
            training_symbol="EURUSD",
            features=[[0.0], [1.0], [2.0]],
            labels=[-1, 0, 1],
            timestamps=["2025-01-01T00:05:00Z"] * 3,
            symbols=["EURUSD"] * 3,
            observation_ids=["position-1:bar-1", "position-1:bar-2", "position-1:bar-3"],
            group_ids=["position-1"] * 3,
            state_timestamps=[
                "2025-01-01T00:01:00Z",
                "2025-01-01T00:02:00Z",
                "2025-01-01T00:03:00Z",
            ],
        )
        dataset = _validate_and_order(request)
        self.assertEqual(dataset.timestamps, ["2025-01-01T00:05:00Z"] * 3)
        self.assertEqual(dataset.symbols, ["EURUSD"] * 3)

    def test_duplicate_observation_id_fails_closed(self) -> None:
        request = TrainRequest(
            run_id="duplicate-observation-id",
            model_type="exit_decision_model",
            training_symbol="EURUSD",
            features=[[0.0], [1.0]],
            labels=[-1, 1],
            timestamps=["2025-01-01T00:05:00Z"] * 2,
            symbols=["EURUSD"] * 2,
            observation_ids=["same", "same"],
            group_ids=["position-1"] * 2,
            state_timestamps=[
                "2025-01-01T00:01:00Z",
                "2025-01-01T00:02:00Z",
            ],
        )
        with self.assertRaisesRegex(ValueError, "DUPLICATE_OBSERVATION_ID"):
            _validate_and_order(request)

    def test_default_request_without_timestamps_remains_schema_compatible(self) -> None:
        request = TrainRequest(
            run_id="legacy",
            model_type="technical_direction_model",
            features=[[0.0], [1.0]],
            labels=[-1, 1],
        )
        dataset = _validate_and_order(request)
        self.assertIsNone(dataset.timestamps)
        self.assertEqual(dataset.features.shape, (2, 1))

    def test_legacy_data_cannot_pass_required_walk_forward_gate(self) -> None:
        dataset = Dataset(
            features=np.zeros((3, 1)),
            labels=np.asarray([-1, 0, 1]),
            encoded_labels=np.asarray([0, 1, 2]),
            label_classes=np.asarray([-1, 0, 1]),
            timestamps=None,
            symbols=None,
            returns=None,
            transaction_costs=None,
            feature_names=["x"],
        )
        passed, reasons = _quality_gate({}, dataset, Settings())
        self.assertFalse(passed)
        self.assertIn("PURGED_WALK_FORWARD_REQUIRED", reasons)
        self.assertIn("WALK_FORWARD_FOLDS_BELOW_MINIMUM", reasons)
        self.assertIn("WALK_FORWARD_SEEDS_BELOW_MINIMUM", reasons)


if __name__ == "__main__":
    unittest.main()
