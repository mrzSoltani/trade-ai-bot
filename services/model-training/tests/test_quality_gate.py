import unittest

import numpy as np

from app.config import Settings
from app.train import (
    Dataset,
    _classification_metrics,
    _json_safe,
    _numeric_summary,
    _quality_gate,
    _return_proxy_metrics,
    _sanitize_metrics,
    _select_decision_threshold,
    _thresholded_predictions,
    _trend_following_baseline,
)


class DecisionThresholdTests(unittest.TestCase):
    def test_horizon_capacity_adapts_calibration_without_lowering_oos_gate(
        self,
    ) -> None:
        sample_count = 120
        directional = np.linspace(.49, .05, sample_count)
        probabilities = np.column_stack(
            (
                directional,
                1.0 - directional - .01,
                np.full(sample_count, .01),
            )
        )

        class OverlappingModel:
            classes_ = np.asarray([0, 1, 2], dtype=np.int32)

            def predict_proba(self, features: np.ndarray) -> np.ndarray:
                return probabilities[features[:, 0].astype(np.int64)]

        label_classes = np.asarray([-1, 0, 1], dtype=np.int8)
        labels = np.resize(label_classes, sample_count)
        start = np.datetime64("2026-01-01T00:00")
        timestamps = [
            str(start + np.timedelta64(index, "m")) + ":00Z"
            for index in range(sample_count)
        ]
        dataset = Dataset(
            features=np.arange(sample_count, dtype=np.float64)[:, None],
            labels=labels,
            encoded_labels=np.searchsorted(label_classes, labels),
            label_classes=label_classes,
            timestamps=timestamps,
            symbols=["EURUSD"] * sample_count,
            returns=np.zeros(sample_count, dtype=np.float64),
            transaction_costs=np.zeros(sample_count, dtype=np.float64),
            feature_names=["row"],
            returns_long=np.full(sample_count, .01, dtype=np.float64),
            returns_short=np.full(sample_count, .01, dtype=np.float64),
            holding_period_minutes=15,
        )
        settings = Settings(
            # Deliberately impossible inside this fold: at most eight
            # non-overlapping 15-minute entries exist. The independent final
            # quality gate still retains this configured value of forty.
            model_min_validation_active_trades=40,
            model_max_validation_active_trade_rate=.15,
            model_threshold_min_feasible_trade_fraction=.25,
            model_decision_threshold_min=-1.0,
            model_decision_threshold_max=.5,
            model_decision_threshold_steps=21,
        )

        threshold, diagnostics = _select_decision_threshold(
            OverlappingModel(), dataset, slice(0, sample_count), settings, 0.0
        )

        self.assertLess(threshold, 0.0)
        self.assertEqual(
            diagnostics["threshold_search_configured_min_active_trades"],
            40.0,
        )
        self.assertEqual(
            diagnostics["threshold_search_feasible_active_trades"], 8.0
        )
        self.assertEqual(diagnostics["threshold_search_capacity_adjusted"], 1.0)
        self.assertEqual(diagnostics["threshold_search_min_active_trades"], 2.0)
        self.assertGreater(diagnostics["threshold_search_valid_candidates"], 0)
        self.assertGreaterEqual(
            diagnostics["threshold_search_selected_active_trades"], 2.0
        )
        self.assertLessEqual(
            diagnostics["threshold_search_selected_active_trades"], 8.0
        )

    def test_signed_calibration_restores_ranked_rare_directions_within_band(
        self,
    ) -> None:
        sample_count = 100
        labels = np.zeros(sample_count, dtype=np.int8)
        labels[0] = -1
        labels[1] = 1
        label_classes = np.asarray([-1, 0, 1], dtype=np.int8)
        probabilities = np.tile(
            np.asarray([0.015, 0.975, 0.010], dtype=np.float64),
            (sample_count, 1),
        )
        probabilities[:5] = np.asarray([0.15, 0.80, 0.05])
        probabilities[5:10] = np.asarray([0.05, 0.80, 0.15])

        class RankedRareModel:
            classes_ = np.asarray([0, 1, 2], dtype=np.int32)

            def predict_proba(self, features: np.ndarray) -> np.ndarray:
                return probabilities[features[:, 0].astype(np.int64)]

        long_returns = np.full(sample_count, 0.01, dtype=np.float64)
        short_returns = np.full(sample_count, 0.01, dtype=np.float64)
        dataset = Dataset(
            features=np.arange(sample_count, dtype=np.float64)[:, None],
            labels=labels,
            encoded_labels=np.searchsorted(label_classes, labels),
            label_classes=label_classes,
            timestamps=None,
            symbols=None,
            returns=np.zeros(sample_count, dtype=np.float64),
            transaction_costs=np.zeros(sample_count, dtype=np.float64),
            feature_names=["row"],
            returns_long=long_returns,
            returns_short=short_returns,
        )
        settings = Settings(
            model_min_validation_active_trades=4,
            model_max_validation_active_trade_rate=0.10,
            model_decision_threshold_min=-1.0,
            model_decision_threshold_max=0.5,
            model_decision_threshold_steps=21,
        )

        threshold, diagnostics = _select_decision_threshold(
            RankedRareModel(),
            dataset,
            slice(0, sample_count),
            settings,
            0.0,
        )

        self.assertLess(threshold, 0.0)
        self.assertGreater(diagnostics["threshold_search_valid_candidates"], 0)
        self.assertGreaterEqual(
            diagnostics["threshold_search_selected_active_trades"], 4
        )
        self.assertLessEqual(
            diagnostics["threshold_search_selected_active_trades"], 10
        )
        all_trade = _thresholded_predictions(
            probabilities,
            RankedRareModel.classes_,
            label_classes,
            -1.0,
        )
        self.assertEqual(int(np.sum(all_trade != 1)), sample_count)

    def test_signed_threshold_uses_only_the_supplied_calibration_slice(
        self,
    ) -> None:
        probabilities = np.asarray(
            [[0.15, 0.80, 0.05]] * 5
            + [[0.05, 0.80, 0.15]] * 5
            + [[0.01, 0.98, 0.01]] * 10,
            dtype=np.float64,
        )

        class SliceModel:
            classes_ = np.asarray([0, 1, 2], dtype=np.int32)

            def predict_proba(self, features: np.ndarray) -> np.ndarray:
                return probabilities[features[:, 0].astype(np.int64)]

        labels = np.resize(np.asarray([-1, 0, 1], dtype=np.int8), 20)
        base = Dataset(
            features=np.arange(20, dtype=np.float64)[:, None],
            labels=labels,
            encoded_labels=np.searchsorted(np.asarray([-1, 0, 1]), labels),
            label_classes=np.asarray([-1, 0, 1]),
            timestamps=None,
            symbols=None,
            returns=np.zeros(20),
            transaction_costs=np.zeros(20),
            feature_names=["row"],
            returns_long=np.asarray([0.01] * 10 + [-100.0] * 10),
            returns_short=np.asarray([0.01] * 10 + [-100.0] * 10),
        )
        mutated = Dataset(
            **{
                **base.__dict__,
                "returns_long": np.asarray([0.01] * 10 + [100.0] * 10),
                "returns_short": np.asarray([0.01] * 10 + [100.0] * 10),
            }
        )
        settings = Settings(
            model_min_validation_active_trades=2,
            model_max_validation_active_trade_rate=0.50,
            model_decision_threshold_min=-1.0,
        )
        first = _select_decision_threshold(
            SliceModel(), base, slice(0, 10), settings, 0.0
        )
        second = _select_decision_threshold(
            SliceModel(), mutated, slice(0, 10), settings, 0.0
        )
        self.assertEqual(first, second)

    def test_impulse_sidecar_uses_event_quality_not_directional_pnl_gate(self) -> None:
        dataset = Dataset(
            features=np.zeros((100, 2)),
            labels=np.resize(np.asarray([0, 1]), 100),
            encoded_labels=np.resize(np.asarray([0, 1]), 100),
            label_classes=np.asarray([0, 1]),
            timestamps=None,
            symbols=["EURUSD"] * 100,
            returns=None,
            transaction_costs=None,
            feature_names=["a", "b"],
            training_symbol="EURUSD",
        )
        settings = Settings(
            model_walk_forward_folds=3,
            model_walk_forward_min_seeds=3,
            model_impulse_min_test_positive_samples=10,
        )
        metrics = {
            "walk_forward_leakage_guard_passed": 1.0,
            "walk_forward_fold_count": 3.0,
            "walk_forward_seed_count": 3.0,
            "locked_holdout_used_for_selection": 0.0,
            "per_symbol_estimator_contract_passed": 1.0,
            "per_symbol_sample_count": 10_000.0,
            "per_symbol_split_gate_passed": 1.0,
            "per_symbol_horizon_contract_passed": 1.0,
            "validation_oos_roc_auc": 0.61,
            "validation_oos_positive_rate": 0.10,
            "validation_oos_average_precision": 0.16,
            "test_roc_auc": 0.62,
            "test_positive_rate": 0.10,
            "test_average_precision": 0.17,
            "test_positive_count": 20.0,
        }
        for model_type in ("unified_impulse_5m", "unified_opportunity_5m"):
            with self.subTest(model_type=model_type):
                passed, reasons = _quality_gate(
                    metrics,
                    dataset,
                    settings,
                    model_type,
                )
                self.assertTrue(passed, reasons)

    def test_opportunity_gate_accepts_legacy_validation_metric_names(self) -> None:
        dataset = Dataset(
            features=np.zeros((100, 2)),
            labels=np.resize(np.asarray([0, 1]), 100),
            encoded_labels=np.resize(np.asarray([0, 1]), 100),
            label_classes=np.asarray([0, 1]),
            timestamps=None,
            symbols=["EURUSD"] * 100,
            returns=None,
            transaction_costs=None,
            feature_names=["a", "b"],
            training_symbol="EURUSD",
        )
        settings = Settings(
            model_walk_forward_folds=3,
            model_walk_forward_min_seeds=3,
            model_impulse_min_test_positive_samples=10,
        )
        passed, reasons = _quality_gate(
            {
                "walk_forward_leakage_guard_passed": 1.0,
                "walk_forward_fold_count": 3.0,
                "walk_forward_seed_count": 3.0,
                "locked_holdout_used_for_selection": 0.0,
                "per_symbol_estimator_contract_passed": 1.0,
                "per_symbol_sample_count": 10_000.0,
                "per_symbol_split_gate_passed": 1.0,
                "per_symbol_horizon_contract_passed": 1.0,
                "validation_roc_auc": 0.61,
                "validation_positive_rate": 0.10,
                "validation_average_precision": 0.16,
                "test_roc_auc": 0.62,
                "test_positive_rate": 0.10,
                "test_average_precision": 0.17,
                "test_positive_count": 20.0,
            },
            dataset,
            settings,
            "unified_opportunity_5m",
        )

        self.assertTrue(passed, reasons)

    def test_invalid_probability_rows_fail_closed_instead_of_fake_zero_loss(self) -> None:
        with self.assertRaisesRegex(
            ValueError,
            "CLASSIFICATION_PROBABILITY_MASS_INVALID",
        ):
            _classification_metrics(
                "test",
                np.asarray([0, 1]),
                np.asarray([0, 1]),
                np.asarray([[0.0, 0.0], [0.2, 0.8]]),
                np.asarray([0, 1]),
            )

    def test_opportunity_gate_reports_its_own_probability_failure_codes(self) -> None:
        dataset = Dataset(
            features=np.zeros((100, 2)),
            labels=np.resize(np.asarray([0, 1]), 100),
            encoded_labels=np.resize(np.asarray([0, 1]), 100),
            label_classes=np.asarray([0, 1]),
            timestamps=None,
            symbols=["EURUSD"] * 100,
            returns=None,
            transaction_costs=None,
            feature_names=["a", "b"],
            training_symbol="EURUSD",
        )
        settings = Settings(
            model_walk_forward_folds=3,
            model_walk_forward_min_seeds=3,
            model_impulse_min_test_positive_samples=10,
        )
        passed, reasons = _quality_gate(
            {
                "walk_forward_leakage_guard_passed": 1.0,
                "walk_forward_fold_count": 3.0,
                "walk_forward_seed_count": 3.0,
                "locked_holdout_used_for_selection": 0.0,
                "per_symbol_estimator_contract_passed": 1.0,
                "per_symbol_sample_count": 10_000.0,
                "per_symbol_split_gate_passed": 1.0,
                "per_symbol_horizon_contract_passed": 1.0,
                "validation_oos_roc_auc": 0.50,
                "validation_oos_positive_rate": 0.10,
                "validation_oos_average_precision": 0.10,
                "test_roc_auc": 0.50,
                "test_positive_rate": 0.10,
                "test_average_precision": 0.10,
                "test_positive_count": 20.0,
            },
            dataset,
            settings,
            "unified_opportunity_5m",
        )

        self.assertFalse(passed)
        self.assertTrue(reasons)
        self.assertTrue(all(reason.startswith("OPPORTUNITY_") for reason in reasons))

    def test_all_non_finite_walk_forward_summary_is_rejected_not_raised(self) -> None:
        summary = _numeric_summary([float("nan"), float("inf")])
        metrics, invalid = _sanitize_metrics({
            f"walk_forward_sparse_{name}": value
            for name, value in summary.items()
        })
        self.assertEqual(set(metrics.values()), {0.0})
        self.assertEqual(
            invalid,
            [
                "walk_forward_sparse_best",
                "walk_forward_sparse_iqr",
                "walk_forward_sparse_median",
                "walk_forward_sparse_worst",
            ],
        )

    def test_non_finite_evaluation_values_are_json_safe_and_reported(self) -> None:
        metrics, invalid = _sanitize_metrics(
            {
                "accuracy": 0.75,
                "roc_auc": float("nan"),
                "sharpe": float("inf"),
            }
        )
        self.assertEqual(metrics["accuracy"], 0.75)
        self.assertEqual(metrics["roc_auc"], 0.0)
        self.assertEqual(metrics["sharpe"], 0.0)
        self.assertEqual(invalid, ["roc_auc", "sharpe"])

        metadata = _json_safe(
            {
                "folds": [
                    {"roc_auc": np.float64("nan")},
                    {"sharpe": np.float64("-inf")},
                ]
            }
        )
        self.assertIsNone(metadata["folds"][0]["roc_auc"])
        self.assertIsNone(metadata["folds"][1]["sharpe"])

    def test_weak_direction_is_converted_to_no_trade(self) -> None:
        probabilities = np.asarray(
            [
                [0.20, 0.35, 0.45],
                [0.60, 0.25, 0.15],
                [0.20, 0.55, 0.25],
            ],
            dtype=np.float64,
        )
        predicted = _thresholded_predictions(
            probabilities,
            np.asarray([0, 1, 2]),
            np.asarray([-1, 0, 1]),
            0.15,
        )
        self.assertEqual(predicted.tolist(), [1, 0, 1])

    def test_negative_signed_margin_can_recover_ranked_direction(self) -> None:
        predicted = _thresholded_predictions(
            np.asarray([[0.20, 0.55, 0.25]], dtype=np.float64),
            np.asarray([0, 1, 2]),
            np.asarray([-1, 0, 1]),
            -0.31,
        )
        self.assertEqual(predicted.tolist(), [2])

    def test_negative_out_of_sample_result_fails_gate(self) -> None:
        dataset = Dataset(
            features=np.zeros((10, 2)),
            labels=np.asarray([-1, 0, 1, 0, -1, 1, 0, -1, 1, 0]),
            encoded_labels=np.asarray([0, 1, 2, 1, 0, 2, 1, 0, 2, 1]),
            label_classes=np.asarray([-1, 0, 1]),
            timestamps=None,
            symbols=None,
            returns=np.zeros(10),
            transaction_costs=np.zeros(10),
            feature_names=["a", "b"],
        )
        settings = Settings(
            model_min_validation_active_trades=1,
            model_min_test_active_trades=1,
        )
        passed, reasons = _quality_gate(
            {
                "validation_net_return_proxy": -0.01,
                "test_net_return_proxy": -0.02,
                "test_sharpe_proxy": -1.0,
                "test_max_drawdown_proxy": -0.20,
                "stress_test_net_return_proxy": -0.03,
                "validation_active_trade_count": 5.0,
                "test_active_trade_count": 5.0,
                "test_balanced_accuracy": 0.50,
            },
            dataset,
            settings,
        )
        self.assertFalse(passed)
        self.assertIn("TEST_NET_RETURN_NOT_POSITIVE", reasons)
        self.assertIn("TEST_DRAWDOWN_ABOVE_MAXIMUM", reasons)

    def test_trend_baseline_is_cost_aware_and_fixed(self) -> None:
        names = [
            "atr_pct",
            "ema_spread_atr",
            "ema_fast_slope_4_atr",
            "log_return_16",
            "spread_atr",
            "regime_trend",
        ]
        dataset = Dataset(
            features=np.asarray(
                [
                    [0.001, 0.20, 0.10, 0.001, 0.10, 1.0],
                    [0.001, -0.20, -0.10, -0.001, 0.10, 1.0],
                ]
            ),
            labels=np.asarray([1, -1]),
            encoded_labels=np.asarray([1, 0]),
            label_classes=np.asarray([-1, 0, 1]),
            timestamps=None,
            symbols=None,
            returns=np.asarray([0.01, -0.01]),
            transaction_costs=np.asarray([0.001, 0.001]),
            feature_names=names,
        )
        metrics = _trend_following_baseline(
            dataset,
            slice(0, 2),
            "baseline",
            0.0,
        )
        self.assertEqual(metrics["baseline_active_trade_count"], 2.0)
        self.assertGreater(metrics["baseline_net_return_proxy"], 0.0)

    def test_unified_trend_baseline_uses_m5_setup_and_m15_regime(self) -> None:
        names = [
            "m5_atr_pct",
            "m5_ema_spread_atr",
            "m5_return_12",
            "m5_spread_pct",
            "m5_valid_history",
            "m15_trend_direction",
            "m15_valid_history",
        ]
        dataset = Dataset(
            features=np.asarray(
                [
                    [0.001, 0.10, 0.001, 0.0001, 1.0, 1.0, 1.0],
                    [0.001, -0.10, -0.001, 0.0001, 1.0, -1.0, 1.0],
                    [0.001, 0.20, 0.001, 0.0001, 1.0, 1.0, 1.0],
                    [0.001, -0.20, -0.001, 0.0001, 1.0, -1.0, 1.0],
                ]
            ),
            labels=np.asarray([1, -1, 1, -1]),
            encoded_labels=np.asarray([2, 0, 2, 0]),
            label_classes=np.asarray([-1, 0, 1]),
            timestamps=[
                "2026-01-01T00:00:00Z",
                "2026-01-01T00:00:00Z",
                "2026-01-01T00:25:00Z",
                "2026-01-01T00:25:00Z",
            ],
            symbols=["EURUSD", "XAUUSD", "EURUSD", "XAUUSD"],
            returns=np.asarray([0.0, 0.0, 0.01, -0.01]),
            returns_long=np.asarray([0.0, 0.0, 0.01, -0.01]),
            returns_short=np.asarray([0.0, 0.0, -0.01, 0.01]),
            transaction_costs=np.asarray([0.0, 0.0, 0.001, 0.001]),
            feature_names=names,
        )
        metrics = _trend_following_baseline(
            dataset,
            slice(2, 4),
            "baseline",
            0.0,
        )
        self.assertEqual(metrics["baseline_available"], 1.0)
        self.assertEqual(metrics["baseline_active_trade_count"], 2.0)
        self.assertGreater(metrics["baseline_net_return_proxy"], 0.0)

    def test_return_proxy_does_not_count_overlapping_m1_entries(self) -> None:
        metrics = _return_proxy_metrics(
            "test",
            np.asarray([1, 1, 1, 1]),
            np.zeros(4),
            np.asarray([-1, 0, 1]),
            0.0,
            np.zeros(4),
            np.full(4, 0.01),
            np.full(4, -0.01),
            [
                "2026-01-01T00:00:00Z",
                "2026-01-01T00:01:00Z",
                "2026-01-01T00:02:00Z",
                "2026-01-01T00:03:00Z",
            ],
            ["EURUSD", "EURUSD", "EURUSD", "EURUSD"],
            5,
        )
        self.assertEqual(metrics["test_active_trade_count"], 1.0)
        self.assertAlmostEqual(metrics["test_net_return_proxy"], 0.01)

    def test_sparse_profitable_model_uses_auc_and_directional_hit_rate(self) -> None:
        dataset = Dataset(
            features=np.zeros((100, 2)),
            labels=np.resize(np.asarray([-1, 0, 1]), 100),
            encoded_labels=np.resize(np.asarray([0, 1, 2]), 100),
            label_classes=np.asarray([-1, 0, 1]),
            timestamps=None,
            symbols=None,
            returns=np.zeros(100),
            transaction_costs=np.zeros(100),
            feature_names=["a", "b"],
        )
        settings = Settings(
            model_min_validation_active_trades=40,
            model_min_test_active_trades=40,
            model_min_test_balanced_accuracy=0.0,
            model_require_walk_forward=False,
        )
        passed, reasons = _quality_gate(
            {
                "validation_net_return_proxy": 0.01,
                "test_net_return_proxy": 0.01,
                "test_sharpe_proxy": 0.5,
                "test_max_drawdown_proxy": -0.02,
                "validation_active_trade_count": 50.0,
                "test_active_trade_count": 40.0,
                "test_balanced_accuracy": 0.33,
                "test_roc_auc_ovr_macro": 0.57,
                "stress_test_net_return_proxy": 0.005,
                "validation_directional_hit_rate": 0.56,
                "test_directional_hit_rate": 0.54,
                "baseline_trend_test_available": 1.0,
                "baseline_trend_test_active_trade_count": 40.0,
                "baseline_trend_test_net_return_proxy": -0.01,
            },
            dataset,
            settings,
        )
        self.assertTrue(passed, reasons)

    def test_walk_forward_gate_uses_stitched_oos_validation_metrics(self) -> None:
        dataset = Dataset(
            features=np.zeros((100, 2)),
            labels=np.resize(np.asarray([-1, 0, 1]), 100),
            encoded_labels=np.resize(np.asarray([0, 1, 2]), 100),
            label_classes=np.asarray([-1, 0, 1]),
            timestamps=None,
            symbols=None,
            returns=np.zeros(100),
            transaction_costs=np.zeros(100),
            feature_names=["a", "b"],
        )
        settings = Settings(
            model_min_validation_active_trades=10,
            model_min_test_active_trades=10,
            model_min_test_roc_auc=0.0,
            model_min_validation_directional_hit_rate=0.52,
            model_min_test_directional_hit_rate=0.0,
            model_require_outperform_trend_baseline=False,
        )
        passed, reasons = _quality_gate(
            {
                "walk_forward_leakage_guard_passed": 1.0,
                "walk_forward_fold_count": 3.0,
                "walk_forward_seed_count": 3.0,
                "locked_holdout_used_for_selection": 0.0,
                # These legacy aliases are deliberately optimistic. A
                # walk-forward gate must ignore them in favor of stitched OOS.
                "validation_net_return_proxy": 0.50,
                "validation_active_trade_count": 100.0,
                "validation_directional_hit_rate": 0.90,
                "validation_oos_net_return_proxy": -0.01,
                "validation_oos_active_trade_count": 2.0,
                "validation_oos_directional_hit_rate": 0.40,
                "test_net_return_proxy": 0.01,
                "test_sharpe_proxy": 0.5,
                "test_max_drawdown_proxy": -0.02,
                "test_active_trade_count": 20.0,
                "test_directional_hit_rate": 0.55,
                "test_roc_auc_ovr_macro": 0.60,
                "stress_test_net_return_proxy": 0.005,
            },
            dataset,
            settings,
        )
        self.assertFalse(passed)
        self.assertIn("VALIDATION_NET_RETURN_NOT_POSITIVE", reasons)
        self.assertIn("VALIDATION_ACTIVE_TRADES_BELOW_MINIMUM", reasons)
        self.assertIn(
            "VALIDATION_DIRECTIONAL_HIT_RATE_BELOW_MINIMUM",
            reasons,
        )

    def test_sequence_challenger_uses_its_independent_three_fold_floor(self) -> None:
        settings = Settings(
            model_walk_forward_folds=4,
            model_sequence_min_walk_forward_folds=3,
        )
        metrics = {
            "walk_forward_leakage_guard_passed": 1.0,
            "walk_forward_fold_count": 3.0,
            "walk_forward_seed_count": 3.0,
            "locked_holdout_used_for_selection": 0.0,
        }
        tabular = Dataset(
            features=np.zeros((12, 2)),
            labels=np.resize(np.asarray([-1, 0, 1]), 12),
            encoded_labels=np.resize(np.asarray([0, 1, 2]), 12),
            label_classes=np.asarray([-1, 0, 1]),
            timestamps=None,
            symbols=None,
            returns=np.zeros(12),
            transaction_costs=np.zeros(12),
            feature_names=["a", "b"],
        )
        sequence = Dataset(
            **{
                **tabular.__dict__,
                "input_contract": {
                    "version": "causal-sequence-v1",
                    "kind": "causal_sequence",
                },
            }
        )

        _, tabular_reasons = _quality_gate(metrics, tabular, settings)
        _, sequence_reasons = _quality_gate(metrics, sequence, settings)

        self.assertIn("WALK_FORWARD_FOLDS_BELOW_MINIMUM", tabular_reasons)
        self.assertNotIn(
            "WALK_FORWARD_FOLDS_BELOW_MINIMUM",
            sequence_reasons,
        )

    def test_model_that_only_survives_optimistic_cost_is_rejected(self) -> None:
        dataset = Dataset(
            features=np.zeros((100, 2)),
            labels=np.resize(np.asarray([-1, 0, 1]), 100),
            encoded_labels=np.resize(np.asarray([0, 1, 2]), 100),
            label_classes=np.asarray([-1, 0, 1]),
            timestamps=None,
            symbols=None,
            returns=np.zeros(100),
            transaction_costs=np.zeros(100),
            feature_names=["a", "b"],
        )
        settings = Settings(
            model_min_validation_active_trades=1,
            model_min_test_active_trades=1,
            model_min_test_roc_auc=0.0,
            model_min_validation_directional_hit_rate=0.0,
            model_min_test_directional_hit_rate=0.0,
            model_require_outperform_trend_baseline=False,
        )
        passed, reasons = _quality_gate(
            {
                "validation_net_return_proxy": 0.01,
                "test_net_return_proxy": 0.001,
                "stress_test_net_return_proxy": -0.001,
                "test_sharpe_proxy": 0.2,
                "test_max_drawdown_proxy": -0.01,
                "validation_active_trade_count": 5.0,
                "test_active_trade_count": 5.0,
            },
            dataset,
            settings,
        )
        self.assertFalse(passed)
        self.assertIn("STRESS_TEST_RETURN_NOT_ABOVE_MINIMUM", reasons)


if __name__ == "__main__":
    unittest.main()
