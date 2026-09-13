from __future__ import annotations

import unittest

import numpy as np

from app.config import Settings
from app.schemas import SelectionTrialLedger, TrainRequest
from app.train import (
    _feature_stability_evidence_records,
    _nested_selection_trial_ledger,
    _selection_bias_evidence,
    _validate_and_order,
)
from app.unified_contract import (
    UNIFIED_EVENT_FEATURE_COUNT,
    UNIFIED_EVENT_SIDECAR_FEATURE_COUNT,
    UNIFIED_EVENT_STATE_VERSION,
    UNIFIED_IDENTITY_FEATURE_NAMES,
    UNIFIED_SYMBOL_AWARE_FEATURE_COUNT,
    UNIFIED_SYMBOL_AWARE_STATE_VERSION,
    expected_identity,
    validate_symbol_aware_training_contract,
)


class UnifiedSymbolAwareContractTests(unittest.TestCase):
    def setUp(self) -> None:
        prefix_count = (
            UNIFIED_SYMBOL_AWARE_FEATURE_COUNT
            - len(UNIFIED_IDENTITY_FEATURE_NAMES)
        )
        self.feature_names = [
            f"feature_{index}" for index in range(prefix_count)
        ] + list(UNIFIED_IDENTITY_FEATURE_NAMES)
        self.features = np.asarray(
            [[0.0] * prefix_count + list(expected_identity("XAUUSD"))],
            dtype=np.float64,
        )

    def validate(self, **overrides: object) -> None:
        values = {
            "model_type": "unified_market_5m",
            "state_version": UNIFIED_SYMBOL_AWARE_STATE_VERSION,
            "feature_set_version": UNIFIED_SYMBOL_AWARE_STATE_VERSION,
            "feature_names": self.feature_names,
            "features": self.features,
            "symbols": ["XAUUSD"],
            "training_symbol": "XAUUSD",
        }
        values.update(overrides)
        validate_symbol_aware_training_contract(**values)

    def test_exact_v7_symbol_identity_is_accepted(self) -> None:
        self.validate()

    def test_legacy_v6_is_never_shape_compatible(self) -> None:
        with self.assertRaisesRegex(
            ValueError,
            "UNIFIED_LEGACY_STATE_INCOMPATIBLE",
        ):
            self.validate(state_version="unified-market-v6")

    def test_row_identity_must_match_symbol_lineage(self) -> None:
        with self.assertRaisesRegex(
            ValueError,
            "UNIFIED_ROW_SYMBOL_IDENTITY_MISMATCH",
        ):
            self.validate(
                symbols=["EURUSD"],
                training_symbol="EURUSD",
            )

    def test_training_symbol_is_required(self) -> None:
        with self.assertRaisesRegex(
            ValueError,
            "UNIFIED_TRAINING_SYMBOL_REQUIRED",
        ):
            self.validate(training_symbol=None)

    def test_pooled_symbols_are_forbidden_even_with_valid_identity(self) -> None:
        second_row = np.asarray(
            [
                [0.0]
                * (
                    UNIFIED_SYMBOL_AWARE_FEATURE_COUNT
                    - len(UNIFIED_IDENTITY_FEATURE_NAMES)
                )
                + list(expected_identity("EURUSD"))
            ],
            dtype=np.float64,
        )
        with self.assertRaisesRegex(
            ValueError,
            "UNIFIED_POOLED_SYMBOL_TRAINING_FORBIDDEN",
        ):
            self.validate(
                features=np.concatenate([self.features, second_row]),
                symbols=["XAUUSD", "EURUSD"],
            )

    def test_unsupported_training_symbol_is_rejected(self) -> None:
        with self.assertRaisesRegex(
            ValueError,
            "UNIFIED_TRAINING_SYMBOL_UNSUPPORTED",
        ):
            self.validate(
                symbols=["BTCUSD"],
                training_symbol="BTCUSD",
            )

    def test_event_sidecar_model_is_also_one_estimator_per_symbol(self) -> None:
        sidecar_names = [
            f"sidecar_{index}"
            for index in range(UNIFIED_EVENT_SIDECAR_FEATURE_COUNT)
        ]
        event_features = np.concatenate(
            [
                self.features,
                np.zeros((1, UNIFIED_EVENT_SIDECAR_FEATURE_COUNT)),
            ],
            axis=1,
        )
        self.assertEqual(event_features.shape[1], UNIFIED_EVENT_FEATURE_COUNT)
        validate_symbol_aware_training_contract(
            model_type="unified_opportunity_5m",
            state_version=UNIFIED_EVENT_STATE_VERSION,
            feature_set_version=UNIFIED_EVENT_STATE_VERSION,
            feature_names=[*self.feature_names, *sidecar_names],
            features=event_features,
            symbols=["XAUUSD"],
            training_symbol="XAUUSD",
        )

    def test_event_sidecar_rejects_pooled_symbols(self) -> None:
        identity_offset = (
            UNIFIED_SYMBOL_AWARE_FEATURE_COUNT
            - len(UNIFIED_IDENTITY_FEATURE_NAMES)
        )
        event_names = [
            *self.feature_names,
            *[
                f"sidecar_{index}"
                for index in range(UNIFIED_EVENT_SIDECAR_FEATURE_COUNT)
            ],
        ]
        xau_row = [
            *self.features[0].tolist(),
            *([0.0] * UNIFIED_EVENT_SIDECAR_FEATURE_COUNT),
        ]
        eur_row = [
            *([0.0] * identity_offset),
            *expected_identity("EURUSD"),
            *([0.0] * UNIFIED_EVENT_SIDECAR_FEATURE_COUNT),
        ]
        with self.assertRaisesRegex(
            ValueError,
            "UNIFIED_POOLED_SYMBOL_TRAINING_FORBIDDEN",
        ):
            validate_symbol_aware_training_contract(
                model_type="unified_opportunity_5m",
                state_version=UNIFIED_EVENT_STATE_VERSION,
                feature_set_version=UNIFIED_EVENT_STATE_VERSION,
                feature_names=event_names,
                features=np.asarray([xau_row, eur_row], dtype=np.float64),
                symbols=["XAUUSD", "EURUSD"],
                training_symbol="XAUUSD",
            )

    def test_model_head_and_label_horizon_must_match(self) -> None:
        with self.assertRaisesRegex(
            ValueError,
            "UNIFIED_HORIZON_CONTRACT_MISMATCH",
        ):
            _validate_and_order(
                TrainRequest(
                    run_id="wrong-symbol-horizon",
                    model_type="unified_market_5m",
                    features=[self.features[0].tolist()] * 2,
                    labels=[-1, 1],
                    symbols=["XAUUSD"] * 2,
                    training_symbol="XAUUSD",
                    feature_names=self.feature_names,
                    state_version=UNIFIED_SYMBOL_AWARE_STATE_VERSION,
                    feature_set_version=UNIFIED_SYMBOL_AWARE_STATE_VERSION,
                    label_contract={"horizonMinutes": 15},
                )
            )


class UnifiedSelectionBiasGateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = Settings(
            _env_file=None,
            model_min_selection_trial_count=4,
            model_max_probability_of_backtest_overfitting=0.5,
            model_min_deflated_sharpe_probability=0.95,
        )

    def test_missing_ledger_is_explicitly_unavailable_and_fails_closed(self) -> None:
        metrics, evidence = _selection_bias_evidence(None, self.settings)
        self.assertEqual(metrics["selection_trial_ledger_complete"], 0.0)
        self.assertEqual(metrics["selection_pbo_available"], 0.0)
        self.assertEqual(metrics["selection_dsr_available"], 0.0)
        self.assertEqual(metrics["selection_bias_gate_passed"], 0.0)
        self.assertEqual(evidence["reason"], "SELECTION_TRIAL_LEDGER_MISSING")

    def test_complete_independent_trial_matrix_can_pass_pbo_and_dsr(self) -> None:
        ledger = SelectionTrialLedger(
            contract_version="selection-trial-ledger-v1",
            candidate_ids=["candidate-a", "candidate-b"],
            trial_ids=["trial-1", "trial-2", "trial-3", "trial-4"],
            current_candidate_id="candidate-a",
            selected_candidate_id="candidate-a",
            in_sample_scores=[
                [0.30, 0.31, 0.29, 0.32],
                [0.10, 0.11, 0.12, 0.09],
            ],
            out_of_sample_scores=[
                [0.22, 0.21, 0.23, 0.20],
                [0.08, 0.09, 0.07, 0.10],
            ],
            candidate_sharpes=[0.10, 0.05],
            selected_candidate_returns=[
                0.020 + ((index % 5) - 2) * 0.001
                for index in range(30)
            ],
        )
        metrics, evidence = _selection_bias_evidence(ledger, self.settings)
        self.assertEqual(metrics["selection_trial_ledger_complete"], 1.0)
        self.assertLessEqual(
            metrics["selection_probability_of_backtest_overfitting"],
            0.5,
        )
        self.assertGreaterEqual(
            metrics["selection_deflated_sharpe_probability"],
            0.95,
        )
        self.assertEqual(metrics["selection_bias_gate_passed"], 1.0)
        self.assertTrue(evidence["passed"])

    def test_nested_fold_trials_do_not_count_seed_replicas_as_trials(self) -> None:
        records = []
        for fold in range(5):
            for seed in (11, 29):
                records.append({
                    "fold": fold,
                    "seed": seed,
                    "metrics": {
                        "selection_model_calibration_net_return_proxy": .03 + fold * .001,
                        "selection_baseline_calibration_net_return_proxy": .005,
                        "validation_net_return_proxy": .02 + fold * .001,
                        "baseline_trend_validation_net_return_proxy": .002,
                        "validation_sharpe_proxy": 1.2 + fold * .05,
                        "baseline_trend_validation_sharpe_proxy": .1,
                    },
                })
        ledger, provenance = _nested_selection_trial_ledger(
            records,
            np.asarray([.01 + ((index % 5) - 2) * .0005 for index in range(30)]),
            algorithm="lightgbm_hurdle",
        )
        self.assertIsNotNone(ledger)
        assert ledger is not None
        self.assertEqual(len(ledger.trial_ids), 5)
        self.assertEqual(provenance["trial_count"], 5)
        metrics, evidence = _selection_bias_evidence(ledger, self.settings)
        self.assertEqual(metrics["selection_trial_ledger_complete"], 1.0)
        self.assertEqual(metrics["selection_bias_gate_passed"], 1.0)
        self.assertTrue(evidence["passed"])

    def test_nested_current_model_must_beat_fixed_calibration_baselines(self) -> None:
        records = [{
            "fold": fold,
            "seed": 7,
            "metrics": {
                "selection_model_calibration_net_return_proxy": -.01,
                "selection_baseline_calibration_net_return_proxy": .01,
                "validation_net_return_proxy": -.02,
                "baseline_trend_validation_net_return_proxy": .005,
                "validation_sharpe_proxy": -1.0,
                "baseline_trend_validation_sharpe_proxy": .2,
            },
        } for fold in range(5)]
        ledger, provenance = _nested_selection_trial_ledger(
            records,
            np.asarray([.01] * 30),
            algorithm="lightgbm_hurdle",
        )
        self.assertIsNone(ledger)
        self.assertEqual(
            provenance["reason"],
            "CURRENT_MODEL_NOT_SELECTED_IN_NESTED_CALIBRATION",
        )

    def test_neural_stability_falls_back_to_frozen_oos_association(self) -> None:
        records, kind = _feature_stability_evidence_records(
            [],
            [
                {
                    "fold": fold,
                    "seed": seed,
                    "association": np.asarray([.2, -.1, .0]),
                }
                for fold in range(3)
                for seed in (1, 2)
            ],
        )
        self.assertEqual(kind, "absolute_oos_outcome_association_fallback")
        self.assertEqual(len(records), 6)
        for record in records:
            self.assertAlmostEqual(float(np.sum(record["importance"])), 1.0)


if __name__ == "__main__":
    unittest.main()
