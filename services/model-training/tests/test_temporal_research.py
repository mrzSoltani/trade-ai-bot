from __future__ import annotations

import unittest

import numpy as np

from app.temporal_research import (
    net_profit_objective,
    oos_feature_association,
    temporal_feature_reasoning,
)


class TemporalResearchTests(unittest.TestCase):
    def test_sequence_association_uses_latest_causal_step(self) -> None:
        # Two time steps × two base features. Only the last feature_a tracks y.
        features = np.array([
            [9, 0, -1, 0],
            [8, 0, 0, 0],
            [7, 0, 1, 0],
        ], dtype=float)
        association = oos_feature_association(features, np.array([-1, 0, 1]), 2)
        self.assertGreater(association[0], .99)
        self.assertEqual(association[1], 0)

    def test_period_reasoning_surfaces_drift_without_execution_authority(self) -> None:
        records = [
            {
                "fold": 0,
                "seed": 41,
                "period_start": "2024-01-01T00:00:00+00:00",
                "period_end": "2024-02-01T00:00:00+00:00",
                "association": np.array([.8, .1, 0.0]),
                "importance": np.array([.8, .2, 0.0]),
                "metrics": {"validation_net_return_proxy": .02},
            },
            {
                "fold": 1,
                "seed": 41,
                "period_start": "2024-03-01T00:00:00+00:00",
                "period_end": "2024-04-01T00:00:00+00:00",
                "association": np.array([.1, .9, 0.0]),
                "importance": np.array([.1, .9, 0.0]),
                "metrics": {"validation_net_return_proxy": .03},
            },
        ]
        report = temporal_feature_reasoning(
            records,
            ["m1_spread_pct", "m15_atr_pct", "symbol_eurusd"],
            algorithm="lightgbm",
            training_symbol="EURUSD",
            horizon_minutes=5,
        )
        self.assertTrue(report["available"])
        self.assertEqual(report["coverage"]["independent_period_count"], 2)
        self.assertEqual(report["emerging_features"][0]["name"], "m15_atr_pct")
        self.assertFalse(report["promotion_authority"])
        self.assertTrue(report["candidate_feature_hypotheses"])

    def test_profit_definition_requires_cost_aware_oos_holdout_and_stress(self) -> None:
        metrics = {
            "validation_oos_net_return_proxy": .02,
            "validation_oos_net_expectancy_proxy": .001,
            "validation_oos_profit_factor_proxy": 1.2,
            "test_net_return_proxy": .01,
            "test_net_expectancy_proxy": .0005,
            "test_profit_factor_proxy": 1.1,
            "test_max_drawdown_proxy": -.04,
            "stress_test_net_return_proxy": .001,
        }
        objective = net_profit_objective(
            metrics,
            maximum_drawdown=.1,
            minimum_profit_factor=1.0,
            quality_gate_passed=True,
        )
        self.assertTrue(objective["all_required_criteria_passed"])
        self.assertFalse(objective["accuracy_or_auc_is_profit"])
        self.assertFalse(objective["guarantees_future_profit"])
        failed = net_profit_objective(
            {**metrics, "stress_test_net_return_proxy": -.001},
            maximum_drawdown=.1,
            minimum_profit_factor=1.0,
            quality_gate_passed=True,
        )
        self.assertFalse(failed["all_required_criteria_passed"])


if __name__ == "__main__":
    unittest.main()
