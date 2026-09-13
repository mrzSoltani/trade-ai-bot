from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.base import clone

from app.config import Settings
from app.patchtst_classifier import PatchTSTLiteClassifier
from app.schemas import TrainRequest
from app.train import build_model, train
from app.unified_contract import (
    UNIFIED_IDENTITY_FEATURE_NAMES,
    UNIFIED_SYMBOL_AWARE_FEATURE_COUNT,
    UNIFIED_SYMBOL_AWARE_STATE_VERSION,
    expected_identity,
)


_V7_FEATURE_NAMES = [
    f"feature_{index}"
    for index in range(
        UNIFIED_SYMBOL_AWARE_FEATURE_COUNT - len(UNIFIED_IDENTITY_FEATURE_NAMES)
    )
] + list(UNIFIED_IDENTITY_FEATURE_NAMES)


def _v7_row(symbol: str, first: float, second: float) -> list[float]:
    prefix_count = (
        UNIFIED_SYMBOL_AWARE_FEATURE_COUNT - len(UNIFIED_IDENTITY_FEATURE_NAMES)
    )
    return (
        [first, second]
        + [0.0] * (prefix_count - 2)
        + list(expected_identity(symbol))
    )


class PatchTSTLiteClassifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        rng = np.random.default_rng(613)
        cls.features = rng.normal(size=(36, 16, 3)).astype(np.float32)
        signal = cls.features[:, -4:, 0].mean(axis=1)
        cls.labels = np.where(signal > 0.2, 1, np.where(signal < -0.2, -1, 0))
        cls.parameters = {
            "sequence_length": 16,
            "feature_count": 3,
            "patch_length": 4,
            "patch_stride": 4,
            "d_model": 8,
            "n_heads": 2,
            "encoder_layers": 1,
            "feedforward_multiplier": 2,
            "dropout": 0.0,
            "epochs": 2,
            "batch_size": 12,
            "learning_rate": 0.002,
            "weight_decay": 0.0,
            "device": "cpu",
            "num_threads": 1,
            "seed": 29,
        }
        cls.model = PatchTSTLiteClassifier(**cls.parameters).fit(
            cls.features,
            cls.labels,
        )

    def test_channel_independent_patch_model_is_probabilistic(self) -> None:
        probabilities = self.model.predict_proba(self.features[:7])
        self.assertEqual(probabilities.shape, (7, 3))
        self.assertTrue(np.isfinite(probabilities).all())
        self.assertTrue(np.allclose(probabilities.sum(axis=1), 1.0))
        self.assertEqual(self.model.architecture_, "PatchTSTLite")
        self.assertEqual(self.model.patch_count_, 4)
        self.assertEqual(self.model.receptive_field_, 16)
        self.assertTrue(self.model.research_only_)
        self.assertFalse(self.model.final_trade_decision_)

    def test_seed_clone_and_joblib_round_trip_are_stable(self) -> None:
        copied = clone(PatchTSTLiteClassifier(**self.parameters)).fit(
            self.features,
            self.labels,
        )
        expected = self.model.predict_proba(self.features[:5])
        np.testing.assert_allclose(
            copied.predict_proba(self.features[:5]),
            expected,
            atol=1e-7,
        )
        with tempfile.TemporaryDirectory() as directory:
            artifact = Path(directory) / "patchtst.joblib"
            joblib.dump({"model": self.model}, artifact)
            restored = joblib.load(artifact)["model"]
        np.testing.assert_allclose(
            restored.predict_proba(self.features[:5]),
            expected,
            atol=1e-7,
        )

    def test_patch_stride_must_cover_both_lookback_edges(self) -> None:
        model = PatchTSTLiteClassifier(
            sequence_length=15,
            feature_count=3,
            patch_length=4,
            patch_stride=4,
            d_model=8,
            n_heads=2,
            encoder_layers=1,
            epochs=1,
        )
        with self.assertRaisesRegex(
            ValueError,
            "PATCHTST_PATCH_STRIDE_DOES_NOT_COVER_LOOKBACK",
        ):
            model.fit(
                np.zeros((4, 15, 3)),
                np.asarray([-1, 0, 1, 0]),
            )

    def test_factory_uses_shared_sequence_contract(self) -> None:
        contract = {
            "kind": "causal_sequence",
            "sequence_length": 16,
            "base_feature_count": 3,
        }
        model = build_model(
            "patchtst",
            class_count=3,
            seed=17,
            configuration=Settings(
                _env_file=None,
                model_patchtst_patch_length=4,
                model_patchtst_patch_stride=4,
                model_patchtst_d_model=8,
                model_patchtst_n_heads=2,
                model_patchtst_encoder_layers=1,
                model_patchtst_epochs=1,
                model_patchtst_device="cpu",
                model_patchtst_num_threads=1,
            ),
            input_contract=contract,
        )
        self.assertIsInstance(model, PatchTSTLiteClassifier)
        self.assertEqual(model.sequence_length, 16)
        self.assertEqual(model.feature_count, 3)

    def test_training_metadata_persists_patch_parameters_and_epoch_curve(self) -> None:
        start = datetime(2026, 2, 2, tzinfo=timezone.utc)
        count = 120
        timestamps = [
            (start + timedelta(minutes=index)).isoformat().replace(
                "+00:00",
                "Z",
            )
            for index in range(count)
        ]
        labels = [(-1, 0, 1)[index % 3] for index in range(count)]
        request = TrainRequest(
            run_id="patchtst-artifact-contract",
            model_type="unified_market_5m",
            algorithm="patchtst",
            features=[
                _v7_row(
                    "EURUSD",
                    float(np.sin(index / 6)),
                    float(np.cos(index / 8)),
                )
                for index in range(count)
            ],
            labels=labels,
            timestamps=timestamps,
            symbols=["EURUSD"] * count,
            training_symbol="EURUSD",
            returns=[0.001 * label for label in labels],
            returns_long=[0.001] * count,
            returns_short=[-0.001] * count,
            transaction_costs=[0.00001] * count,
            feature_names=_V7_FEATURE_NAMES,
            state_version=UNIFIED_SYMBOL_AWARE_STATE_VERSION,
            feature_set_version=UNIFIED_SYMBOL_AWARE_STATE_VERSION,
            sequence_window_ids=["window-a"] * count,
            sequence_available_times=timestamps,
            sequence_length=4,
            sequence_cadence_seconds=60,
            label_contract={"horizonMinutes": 5},
            purge_bars=8,
            embargo_bars=1,
            walk_forward_folds=1,
            walk_forward_seeds=[11],
            locked_holdout_fraction=0.15,
            transaction_cost_bps=0,
        )
        with tempfile.TemporaryDirectory() as directory:
            result = train(
                request,
                Settings(
                    _env_file=None,
                    model_artifacts_dir=directory,
                    model_min_training_samples=30,
                    model_walk_forward_folds=1,
                    model_walk_forward_min_seeds=1,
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
                    model_patchtst_patch_length=2,
                    model_patchtst_patch_stride=2,
                    model_patchtst_d_model=4,
                    model_patchtst_n_heads=2,
                    model_patchtst_encoder_layers=1,
                    model_patchtst_feedforward_multiplier=2,
                    model_patchtst_dropout=0.0,
                    model_patchtst_epochs=1,
                    model_patchtst_batch_size=16,
                    model_patchtst_device="cpu",
                    model_patchtst_num_threads=1,
                ),
            )
            payload = joblib.load(result.artifact_path)
        challenger = payload["metadata"]["neural_challenger"]
        self.assertEqual(challenger["architecture"], "patchtst_lite_v1")
        self.assertTrue(challenger["channel_independent"])
        self.assertEqual(challenger["patch_length"], 2)
        self.assertEqual(challenger["patch_stride"], 2)
        self.assertEqual(challenger["patch_count"], 2)
        self.assertEqual(len(challenger["epoch_curves"]["training_loss"]), 1)
        self.assertTrue(payload["research_only"])
        self.assertEqual(payload["artifact_schema_version"], 5)
        self.assertEqual(payload["training_symbol"], "EURUSD")
        self.assertFalse(payload["pooled_estimator"])


if __name__ == "__main__":
    unittest.main()
