import unittest
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from app.mongo_logger import MongoRunLogger
from app.schemas import TrainRequest, TrainResult


class MongoRunLoggerTests(unittest.TestCase):
    @patch("app.mongo_logger.MongoClient")
    def test_training_run_persists_exact_training_symbol(self, mongo_client) -> None:
        client = MagicMock()
        database = MagicMock()
        runs = MagicMock()
        versions = MagicMock()
        client.__getitem__.return_value = database
        database.__getitem__.side_effect = (
            lambda name: runs if name == "trainingruns" else versions
        )
        mongo_client.return_value = client
        logger = MongoRunLogger(
            SimpleNamespace(mongo_uri="mongodb://localhost", mongo_db_name="test")
        )
        request = TrainRequest(
            run_id="per-symbol-run",
            model_type="unified_market_5m",
            features=[[0.0], [1.0]],
            labels=[-1, 1],
            symbols=["EURUSD", "EURUSD"],
            training_symbol="EURUSD",
        )
        result = TrainResult(
            run_id=request.run_id,
            model_version="unified-eurusd-v5",
            status="rejected",
            metrics={"quality_gate_passed": 0.0},
            metadata={"training_symbol": "EURUSD"},
        )
        now = datetime.now(timezone.utc)

        logger.save_training_run(request, result, now, now)

        record = runs.update_one.call_args.args[1]["$set"]
        self.assertEqual(record["trainingSymbol"], "EURUSD")
        self.assertEqual(record["parameters"]["trainingSymbol"], "EURUSD")

    @patch("app.mongo_logger.MongoClient")
    def test_registry_failure_is_not_reported_as_completed_training(self, mongo_client) -> None:
        client = MagicMock()
        database = MagicMock()
        versions = MagicMock()
        versions.update_one.side_effect = RuntimeError("registry unavailable")
        client.__getitem__.return_value = database
        database.__getitem__.side_effect = (
            lambda name: versions if name == "modelversions" else MagicMock()
        )
        mongo_client.return_value = client
        logger = MongoRunLogger(
            SimpleNamespace(
                mongo_uri="mongodb://localhost",
                mongo_db_name="test",
            )
        )
        request = SimpleNamespace(
            model_type="unified_market_5m",
            algorithm="tabm",
            feature_names=["return_1"],
            features=[[0.1]],
            bundle_id="unified-neural-test",
            label_contract={},
        )
        result = SimpleNamespace(
            run_id="tabm-run-1",
            status="rejected",
            algorithm="tabm",
            model_version="tabm-candidate-1",
            artifact_path="storage/models/tabm-candidate-1.joblib",
            metadata={
                "split": {},
                "symbols": ["EURUSD"],
                "research_only": True,
            },
            metrics={},
        )

        with self.assertRaisesRegex(RuntimeError, "registry unavailable"):
            logger.save_model_version(
                request,
                result,
                datetime.now(timezone.utc),
            )

    @patch("app.mongo_logger.MongoClient")
    def test_rejected_artifact_is_registered_without_promotion(self, mongo_client) -> None:
        client = MagicMock()
        database = MagicMock()
        versions = MagicMock()
        client.__getitem__.return_value = database
        database.__getitem__.side_effect = lambda name: versions if name == "modelversions" else MagicMock()
        mongo_client.return_value = client
        logger = MongoRunLogger(SimpleNamespace(mongo_uri="mongodb://localhost", mongo_db_name="test"))
        request = SimpleNamespace(
            model_type="entry_decision_model",
            algorithm="lightgbm",
            feature_names=["return_1"],
            features=[[0.1]],
            bundle_id="unified-bundle-test",
        )
        result = SimpleNamespace(
            status="rejected",
            model_version="candidate-1",
            artifact_path="storage/models/candidate-1.joblib",
            metadata={
                "split": {},
                "symbols": ["EURUSD"],
                "quality_gate": {
                    "passed": False,
                    "reasons": ["SELECTION_TRIAL_LEDGER_REQUIRED"],
                    "require_hard_promotion_evidence": True,
                    "accuracy_or_auc_can_grant_promotion": False,
                },
            },
            metrics={"test_net_return_proxy": -0.001},
        )

        logger.save_model_version(request, result, datetime.now(timezone.utc))

        record = versions.update_one.call_args.args[1]["$set"]
        self.assertEqual(record["status"], "rejected")
        self.assertEqual(record["modelVersion"], "candidate-1")
        self.assertEqual(record["bundleId"], "unified-bundle-test")
        self.assertEqual(record["trainingPeriod"]["bundleId"], "unified-bundle-test")
        self.assertNotIn("approvedAt", record)

    @patch("app.mongo_logger.MongoClient")
    def test_model_version_retains_every_numeric_hard_promotion_gate(self, mongo_client) -> None:
        client = MagicMock()
        database = MagicMock()
        versions = MagicMock()
        client.__getitem__.return_value = database
        database.__getitem__.side_effect = lambda name: versions if name == "modelversions" else MagicMock()
        mongo_client.return_value = client
        logger = MongoRunLogger(SimpleNamespace(mongo_uri="mongodb://localhost", mongo_db_name="test"))
        request = SimpleNamespace(
            model_type="unified_market_5m",
            algorithm="lightgbm_hurdle",
            feature_names=["return_1"],
            features=[[0.1]],
            bundle_id="unified-v7-test",
            training_symbol="EURUSD",
            state_version="unified-market-v7",
            dataset_version="dataset-v7",
            dataset_manifest_id="manifest-v7",
            feature_set_version="unified-market-v7",
            cost_model_version="cost-v1",
            code_commit="test",
            seed=42,
            label_contract={},
        )
        result = SimpleNamespace(
            status="rejected",
            model_version="candidate-v7",
            artifact_path="storage/models/candidate-v7.joblib",
            metadata={
                "split": {},
                "symbols": ["EURUSD"],
                "training_symbol": "EURUSD",
                "quality_gate": {
                    "passed": False,
                    "reasons": ["SELECTION_TRIAL_LEDGER_REQUIRED"],
                    "require_hard_promotion_evidence": True,
                    "accuracy_or_auc_can_grant_promotion": False,
                },
            },
            metrics={
                "validation_oos_net_return_proxy": -0.01,
                "test_net_return_proxy": -0.02,
                "stress_test_net_return_proxy": -0.03,
                "quality_gate_passed": 0.0,
                "quality_gate_failure_count": 7.0,
                "promotion_scope_evidence_available": 1.0,
                "promotion_locked_holdout_scope_passed": 0.0,
                "selection_trial_ledger_complete": 0.0,
                "selection_bias_gate_passed": 0.0,
                "feature_stability_evidence_available": 1.0,
                "feature_ablation_telemetry_available": 1.0,
                "per_symbol_estimator_contract_passed": 1.0,
                "per_symbol_scope_gate_passed": 0.0,
                "training_only_internal": 123.0,
            },
        )

        logger.save_model_version(request, result, datetime.now(timezone.utc))

        metrics = versions.update_one.call_args.args[1]["$set"]["validationMetrics"]
        record = versions.update_one.call_args.args[1]["$set"]
        self.assertEqual(record["trainingSymbol"], "EURUSD")
        self.assertEqual(record["trainingPeriod"]["trainingSymbol"], "EURUSD")
        self.assertEqual(metrics["quality_gate_passed"], 0.0)
        self.assertEqual(metrics["promotion_scope_evidence_available"], 1.0)
        self.assertEqual(metrics["selection_trial_ledger_complete"], 0.0)
        self.assertEqual(metrics["feature_stability_evidence_available"], 1.0)
        self.assertEqual(metrics["per_symbol_estimator_contract_passed"], 1.0)
        self.assertEqual(metrics["per_symbol_scope_gate_passed"], 0.0)
        self.assertIn("stress_test_net_return_proxy", metrics)
        self.assertNotIn("training_only_internal", metrics)
        promotion = versions.update_one.call_args.args[1]["$set"]["promotionGate"]
        self.assertFalse(promotion["passed"])
        self.assertTrue(promotion["requireHardPromotionEvidence"])
        self.assertFalse(promotion["accuracyOrAucCanGrantPromotion"])
        self.assertEqual(
            promotion["reasons"],
            ["SELECTION_TRIAL_LEDGER_REQUIRED"],
        )


if __name__ == "__main__":
    unittest.main()
