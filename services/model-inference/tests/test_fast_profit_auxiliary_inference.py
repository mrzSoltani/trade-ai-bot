from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import torch
from fastapi import HTTPException

from app.main import _model_auxiliary_prediction
from app.patchtst_classifier import PatchTSTLiteClassifier
from app.sequence_classifier import TemporalConvClassifier


class FastProfitAuxiliaryArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        rng = np.random.default_rng(861)
        cls.features = rng.normal(size=(36, 8, 3)).astype(np.float32)
        score = cls.features[:, -2:, 0].mean(axis=1)
        cls.labels = np.where(score > 0.1, 1, np.where(score < -0.1, -1, 0))

    @staticmethod
    def _attach_auxiliary_heads(model: TemporalConvClassifier) -> None:
        representation_dim = int(model.model_.representation_dim)
        model.model_.auxiliary_heads = torch.nn.ModuleDict(
            {
                "tradeability": torch.nn.Linear(representation_dim, 2),
                "fast_profit_direction": torch.nn.Linear(representation_dim, 3),
                "fast_profit_bars_to_1r": torch.nn.Linear(
                    representation_dim,
                    6,
                ),
                "fast_profit_bars_to_1p5r": torch.nn.Linear(
                    representation_dim,
                    6,
                ),
                "fast_profit_bars_to_2r": torch.nn.Linear(
                    representation_dim,
                    6,
                ),
                "max_favorable_move_r": torch.nn.Linear(
                    representation_dim,
                    1,
                ),
                "max_adverse_move_r": torch.nn.Linear(
                    representation_dim,
                    1,
                ),
            }
        )
        model.fast_profit_auxiliary_contract_ = {
            "version": "fast-profit-multitask-sequence-v1",
            "research_only": True,
            "execution_allowed": False,
        }

    def _tcn(self) -> TemporalConvClassifier:
        return TemporalConvClassifier(
            sequence_length=8,
            feature_count=3,
            hidden_channels=8,
            levels=2,
            kernel_size=3,
            dropout=0,
            epochs=1,
            batch_size=12,
            device="cpu",
            num_threads=1,
            seed=17,
        ).fit(self.features, self.labels)

    def _patchtst(self) -> PatchTSTLiteClassifier:
        return PatchTSTLiteClassifier(
            sequence_length=8,
            feature_count=3,
            patch_length=4,
            patch_stride=4,
            d_model=4,
            n_heads=2,
            encoder_layers=1,
            feedforward_multiplier=1,
            dropout=0,
            epochs=1,
            batch_size=12,
            device="cpu",
            num_threads=1,
            seed=19,
        ).fit(self.features, self.labels)

    @staticmethod
    def _round_trip(model: TemporalConvClassifier) -> TemporalConvClassifier:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sequence.joblib"
            joblib.dump({"model": model}, path)
            return joblib.load(path)["model"]

    def _assert_new_artifact_contract(
        self,
        model: TemporalConvClassifier,
    ) -> None:
        self._attach_auxiliary_heads(model)
        restored = self._round_trip(model)
        main = restored.predict_proba(self.features[:5])
        auxiliary = restored.predict_auxiliary(self.features[:5])

        np.testing.assert_allclose(main.sum(axis=1), 1, atol=1e-6)
        self.assertEqual(
            auxiliary["contract_version"],
            "fast-profit-multitask-sequence-v1",
        )
        self.assertTrue(auxiliary["research_only"])
        self.assertFalse(auxiliary["execution_allowed"])
        self.assertEqual(auxiliary["target_cdf_1r"].shape, (5, 5))
        self.assertEqual(auxiliary["target_cdf_1p5r"].shape, (5, 5))
        self.assertEqual(auxiliary["target_cdf_2r"].shape, (5, 5))
        self.assertEqual(auxiliary["event_probabilities"].shape, (5, 3))
        np.testing.assert_allclose(
            auxiliary["event_probabilities"].sum(axis=1),
            1,
            atol=1e-6,
        )
        self.assertTrue(
            np.all(np.diff(auxiliary["target_cdf_1r"], axis=1) >= -1e-12)
        )
        self.assertTrue(
            np.all(
                auxiliary["target_cdf_2r"]
                <= auxiliary["target_cdf_1p5r"] + 1e-12
            )
        )
        self.assertTrue(
            np.all(
                auxiliary["target_cdf_1p5r"]
                <= auxiliary["target_cdf_1r"] + 1e-12
            )
        )
        self.assertEqual(
            auxiliary["cdf_hierarchy_contract_version"],
            "fast-profit-nested-cdf-hierarchy-v1",
        )
        self.assertEqual(auxiliary["mfe_r"].shape, (5,))
        self.assertEqual(auxiliary["mae_r"].shape, (5,))

    def test_new_tcn_artifact_restores_shared_heads(self) -> None:
        self._assert_new_artifact_contract(self._tcn())

    def test_new_patchtst_artifact_restores_shared_heads(self) -> None:
        self._assert_new_artifact_contract(self._patchtst())

    def test_inference_projects_incoherent_raw_tier_heads_and_reconstructs_arrivals(
        self,
    ) -> None:
        model = self._tcn()
        self._attach_auxiliary_heads(model)
        with torch.no_grad():
            easy = model.model_.auxiliary_heads["fast_profit_bars_to_1r"]
            harder = model.model_.auxiliary_heads["fast_profit_bars_to_1p5r"]
            hardest = model.model_.auxiliary_heads["fast_profit_bars_to_2r"]
            for head in (easy, harder, hardest):
                head.weight.zero_()
            easy.bias.copy_(torch.tensor([5.0, -5.0, -5.0, -5.0, -5.0, -5.0]))
            harder.bias.copy_(torch.tensor([-5.0, 5.0, -5.0, -5.0, -5.0, -5.0]))
            hardest.bias.copy_(torch.tensor([-5.0, -5.0, 5.0, -5.0, -5.0, -5.0]))

        output = self._round_trip(model).predict_auxiliary(self.features[:4])
        self.assertTrue(output["cdf_hierarchy_projection_applied"])
        self.assertTrue(
            np.all(output["target_cdf_2r"] <= output["target_cdf_1p5r"] + 1e-12)
        )
        self.assertTrue(
            np.all(output["target_cdf_1p5r"] <= output["target_cdf_1r"] + 1e-12)
        )
        for suffix in ("1r", "1p5r", "2r"):
            np.testing.assert_allclose(
                np.cumsum(
                    output[f"first_arrival_probabilities_{suffix}"][:, 1:],
                    axis=1,
                ),
                output[f"target_cdf_{suffix}"],
                atol=1e-12,
            )

    def test_legacy_artifact_keeps_main_prediction_and_has_no_fake_auxiliary(self) -> None:
        model = self._tcn()
        for name in (
            "pretrain_epochs",
            "pretrain_mask_ratio",
            "auxiliary_loss_weight",
            "fast_profit_auxiliary_contract_",
        ):
            model.__dict__.pop(name, None)
        model.model_.__dict__.pop("representation_dim", None)
        restored = self._round_trip(model)

        probabilities = restored.predict_proba(self.features[:4])
        self.assertEqual(probabilities.shape[0], 4)
        np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-6)
        self.assertEqual(restored.pretrain_epochs, 0)
        self.assertIsNone(restored.fast_profit_auxiliary_contract_)
        with self.assertRaisesRegex(
            RuntimeError,
            "FAST_PROFIT_AUXILIARY_HEADS_NOT_FITTED",
        ):
            restored.predict_auxiliary(self.features[:1])

    def test_malformed_new_artifact_fails_closed(self) -> None:
        model = self._tcn()
        representation_dim = int(model.model_.representation_dim)
        model.model_.auxiliary_heads = torch.nn.ModuleDict(
            {
                "tradeability": torch.nn.Linear(representation_dim, 2),
                "fast_profit_direction": torch.nn.Linear(representation_dim, 3),
            }
        )
        model.fast_profit_auxiliary_contract_ = {
            "version": "fast-profit-multitask-sequence-v1"
        }
        restored = self._round_trip(model)
        with self.assertRaisesRegex(
            RuntimeError,
            "FAST_PROFIT_AUXILIARY_HEAD_CONTRACT_INVALID",
        ):
            restored.predict_auxiliary(self.features[:1])

    def test_unknown_auxiliary_contract_version_fails_closed(self) -> None:
        model = self._tcn()
        self._attach_auxiliary_heads(model)
        model.fast_profit_auxiliary_contract_["version"] = "unknown-v9"
        with self.assertRaisesRegex(
            RuntimeError,
            "FAST_PROFIT_AUXILIARY_HEADS_NOT_FITTED",
        ):
            model.predict_auxiliary(self.features[:1])

    def test_runtime_adapter_unwraps_new_artifact_and_skips_legacy(self) -> None:
        new_model = self._tcn()
        self._attach_auxiliary_heads(new_model)
        result = _model_auxiliary_prediction(new_model, self.features[:1])
        self.assertEqual(
            result["contract_version"],
            "fast-profit-multitask-sequence-v1",
        )
        self.assertEqual(len(result["target_cdf_1r"]), 5)
        self.assertEqual(len(result["event_probabilities"]), 3)

        legacy = self._tcn()
        self.assertIsNone(
            _model_auxiliary_prediction(legacy, self.features[:1])
        )

    def test_runtime_adapter_rejects_declared_unknown_contract(self) -> None:
        model = self._tcn()
        self._attach_auxiliary_heads(model)
        model.fast_profit_auxiliary_contract_["version"] = "unknown-v9"
        with self.assertRaises(HTTPException) as context:
            _model_auxiliary_prediction(model, self.features[:1])
        self.assertEqual(context.exception.status_code, 422)
        self.assertEqual(
            context.exception.detail,
            "AUXILIARY_MODEL_CONTRACT_INVALID",
        )


if __name__ == "__main__":
    unittest.main()
