import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
from pydantic import ValidationError
from sklearn.base import clone

from app.config import Settings
from app.neural_classifier import TabMClassifier
from app.schemas import TrainRequest
from app.train import build_model


class TabMClassifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        rng = np.random.default_rng(912)
        cls.features = rng.normal(size=(72, 6)).astype(np.float32)
        score = (
            cls.features[:, 0]
            - (0.65 * cls.features[:, 1])
            + (0.2 * cls.features[:, 2])
        )
        cls.labels = np.where(score > 0.55, 1, np.where(score < -0.55, -1, 0))
        cls.parameters = {
            "epochs": 3,
            "batch_size": 24,
            "learning_rate": 0.003,
            "weight_decay": 0.00001,
            "ensemble_size": 3,
            "n_blocks": 1,
            "d_block": 16,
            "dropout": 0.0,
            "device": "cpu",
            "num_threads": 1,
            "seed": 71,
        }
        cls.model = TabMClassifier(**cls.parameters).fit(
            cls.features,
            cls.labels,
        )

    def test_fit_predict_and_ensemble_probability_average(self) -> None:
        probabilities = self.model.predict_proba(self.features[:9])
        predictions = self.model.predict(self.features[:9])
        self.assertEqual(probabilities.shape, (9, 3))
        np.testing.assert_allclose(
            probabilities.sum(axis=1),
            np.ones(9),
            rtol=0.0,
            atol=1e-12,
        )
        self.assertTrue(np.isfinite(probabilities).all())
        self.assertEqual(predictions.shape, (9,))
        self.assertTrue(set(predictions).issubset({-1, 0, 1}))
        self.assertTrue(self.model.research_only_)
        self.assertFalse(self.model.final_trade_decision_)
        self.assertGreater(self.model.parameter_count_, 0)
        self.assertEqual(len(self.model.loss_history_), self.parameters["epochs"])

    def test_joblib_round_trip_keeps_predictions(self) -> None:
        expected = self.model.predict_proba(self.features[:7])
        with tempfile.TemporaryDirectory() as directory:
            artifact = Path(directory) / "tabm-challenger.joblib"
            joblib.dump({"model": self.model, "research_only": True}, artifact)
            restored = joblib.load(artifact)["model"]
            actual = restored.predict_proba(self.features[:7])
        self.assertEqual(
            type(restored).__module__,
            "app.neural_classifier",
        )
        self.assertTrue(np.allclose(actual, expected, atol=1e-7))

    def test_seed_is_deterministic_and_estimator_is_cloneable(self) -> None:
        copied = clone(TabMClassifier(**self.parameters))
        copied.fit(self.features, self.labels)
        expected = self.model.predict_proba(self.features[:11])
        actual = copied.predict_proba(self.features[:11])
        self.assertTrue(np.allclose(actual, expected, atol=1e-7))

    def test_uniqueness_sample_weights_are_supported_and_validated(self) -> None:
        weighted = clone(TabMClassifier(**self.parameters))
        weighted.fit(
            self.features,
            self.labels,
            sample_weight=np.ones(len(self.features), dtype=np.float64),
        )
        np.testing.assert_allclose(
            weighted.predict_proba(self.features[:11]),
            self.model.predict_proba(self.features[:11]),
            atol=1e-7,
        )
        with self.assertRaisesRegex(ValueError, "TABM_SAMPLE_WEIGHT_INVALID"):
            clone(TabMClassifier(**self.parameters)).fit(
                self.features,
                self.labels,
                sample_weight=np.ones(len(self.features) - 1),
            )

    def test_schema_and_factory_expose_only_opt_in_tabm(self) -> None:
        request = TrainRequest(
            run_id="tabm-schema-test",
            model_type="unified_market_5m",
            algorithm="tabm",
            features=[[0.0], [1.0]],
            labels=[0, 1],
        )
        self.assertEqual(request.algorithm, "tabm")
        with self.assertRaises(ValidationError):
            TrainRequest(
                run_id="invalid-neural-algorithm",
                model_type="unified_market_5m",
                algorithm="unapproved_transformer",
                features=[[0.0], [1.0]],
                labels=[0, 1],
            )

        configuration = Settings(
            _env_file=None,
            model_tabm_epochs=3,
            model_tabm_batch_size=24,
            model_tabm_ensemble_size=3,
            model_tabm_n_blocks=1,
            model_tabm_d_block=16,
            model_tabm_dropout=0.0,
            model_tabm_device="cpu",
            model_tabm_num_threads=1,
        )
        built = build_model("tabm", class_count=3, seed=83, configuration=configuration)
        self.assertIsInstance(built, TabMClassifier)
        self.assertEqual(built.seed, 83)
        self.assertEqual(built.deployment_stage, "challenger_shadow")
        self.assertFalse(built.final_trade_decision)


if __name__ == "__main__":
    unittest.main()
