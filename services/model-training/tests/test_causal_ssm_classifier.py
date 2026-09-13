from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.base import clone

from app.causal_ssm_classifier import (
    CausalStateSpaceClassifier,
    _CausalDiagonalSSMBlock,
)
from app.config import Settings
from app.schemas import TrainRequest
from app.train import build_model, train
from app.unified_contract import (
    UNIFIED_IDENTITY_FEATURE_NAMES,
    UNIFIED_SYMBOL_AWARE_FEATURE_COUNT,
    UNIFIED_SYMBOL_AWARE_STATE_VERSION,
    expected_identity,
)


_V7_FEATURE_NAMES = [
    *[
        f"feature_{index}"
        for index in range(
            UNIFIED_SYMBOL_AWARE_FEATURE_COUNT
            - len(UNIFIED_IDENTITY_FEATURE_NAMES)
        )
    ],
    *UNIFIED_IDENTITY_FEATURE_NAMES,
]


def _v7_row(symbol: str, first: float, second: float) -> list[float]:
    row = [0.0] * UNIFIED_SYMBOL_AWARE_FEATURE_COUNT
    row[0] = first
    row[1] = second
    row[-len(UNIFIED_IDENTITY_FEATURE_NAMES):] = expected_identity(symbol)
    return row


class CausalStateSpaceClassifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        rng = np.random.default_rng(811)
        cls.features = rng.normal(size=(36, 8, 3)).astype(np.float32)
        signal = cls.features[:, -3:, 0].sum(axis=1)
        cls.labels = np.where(signal > 0.4, 1, np.where(signal < -0.4, -1, 0))
        cls.parameters = {
            "sequence_length": 8,
            "feature_count": 3,
            "d_model": 8,
            "d_state": 6,
            "layers": 2,
            "feedforward_multiplier": 2,
            "dropout": 0.0,
            "epochs": 2,
            "batch_size": 12,
            "learning_rate": 0.002,
            "weight_decay": 0.0,
            "device": "cpu",
            "num_threads": 1,
            "seed": 43,
        }
        cls.model = CausalStateSpaceClassifier(**cls.parameters).fit(
            cls.features,
            cls.labels,
        )

    def test_probabilistic_shared_encoder_is_shadow_only(self) -> None:
        probabilities = self.model.predict_proba(self.features[:7])
        self.assertEqual(probabilities.shape, (7, 3))
        self.assertTrue(np.isfinite(probabilities).all())
        self.assertTrue(np.allclose(probabilities.sum(axis=1), 1.0))
        self.assertEqual(self.model.architecture_, "CausalDiagonalSSM")
        self.assertEqual(self.model.receptive_field_, 8)
        self.assertEqual(self.model.state_dimension_, 6)
        self.assertTrue(self.model.research_only_)
        self.assertEqual(self.model.deployment_stage_, "challenger_shadow")
        self.assertFalse(self.model.final_trade_decision_)

    def test_state_scan_is_strictly_causal(self) -> None:
        torch.manual_seed(7)
        block = _CausalDiagonalSSMBlock(
            d_model=4,
            d_state=5,
            feedforward_multiplier=2,
            dropout=0.0,
        ).eval()
        values = torch.randn(2, 8, 4)
        changed_future = values.clone()
        changed_future[:, 5:, :] += 100.0
        with torch.no_grad():
            original = block(values)
            modified = block(changed_future)
        torch.testing.assert_close(original[:, :5, :], modified[:, :5, :])

    def test_seed_clone_and_joblib_round_trip_are_stable(self) -> None:
        copied = clone(CausalStateSpaceClassifier(**self.parameters)).fit(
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
            artifact = Path(directory) / "causal-ssm.joblib"
            joblib.dump({"model": self.model}, artifact)
            restored = joblib.load(artifact)["model"]
        np.testing.assert_allclose(
            restored.predict_proba(self.features[:5]),
            expected,
            atol=1e-7,
        )

    def test_factory_reuses_exact_causal_sequence_contract(self) -> None:
        model = build_model(
            "causal_ssm",
            class_count=3,
            seed=17,
            configuration=Settings(
                _env_file=None,
                model_ssm_d_model=8,
                model_ssm_d_state=6,
                model_ssm_layers=1,
                model_ssm_epochs=1,
                model_ssm_device="cpu",
                model_ssm_num_threads=1,
            ),
            input_contract={
                "kind": "causal_sequence",
                "sequence_length": 8,
                "base_feature_count": 3,
            },
        )
        self.assertIsInstance(model, CausalStateSpaceClassifier)
        self.assertEqual(model.sequence_length, 8)
        self.assertEqual(model.feature_count, 3)
        self.assertEqual(model.d_state, 6)

    def test_fast_profit_heads_share_the_state_space_encoder(self) -> None:
        count = len(self.features)
        bars = np.asarray([index % 6 for index in range(count)])
        directions = np.asarray(
            [0 if bar == 0 else (-1 if index % 2 else 1)
             for index, bar in enumerate(bars)]
        )
        auxiliary = {
            "fast_profit_bars_to_1r": bars,
            "fast_profit_bars_to_1p5r": bars.copy(),
            "fast_profit_bars_to_2r": bars.copy(),
            "fast_profit_direction": directions,
            "max_favorable_move_r": np.linspace(0.0, 2.0, count),
            "max_adverse_move_r": np.linspace(1.0, 0.0, count),
        }
        model = CausalStateSpaceClassifier(
            **{**self.parameters, "epochs": 1, "seed": 71}
        ).fit(
            self.features,
            self.labels,
            auxiliary_targets=auxiliary,
        )
        self.assertEqual(
            model.fast_profit_auxiliary_contract_["version"],
            "fast-profit-multitask-sequence-v1",
        )
        self.assertTrue(model.fast_profit_auxiliary_contract_["shared_encoder"])
        prediction = model.predict_auxiliary(self.features[:2])
        self.assertIsNotNone(prediction)
        self.assertEqual(prediction["target_cdf_1r"].shape, (2, 5))

    def test_training_artifact_is_checksummed_and_explicitly_shadow_only(self) -> None:
        start = datetime(2026, 8, 8, tzinfo=timezone.utc)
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
            run_id="causal-ssm-artifact-contract",
            bundle_id="unified-causal-ssm-test-bundle",
            model_type="unified_market_5m",
            algorithm="causal_ssm",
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
                    model_ssm_d_model=4,
                    model_ssm_d_state=4,
                    model_ssm_layers=1,
                    model_ssm_feedforward_multiplier=2,
                    model_ssm_dropout=0.0,
                    model_ssm_epochs=1,
                    model_ssm_batch_size=16,
                    model_ssm_device="cpu",
                    model_ssm_num_threads=1,
                ),
            )
            payload = joblib.load(result.artifact_path)
            checksum = Path(f"{result.artifact_path}.sha256")
            self.assertTrue(checksum.is_file())
        challenger = payload["metadata"]["neural_challenger"]
        self.assertEqual(challenger["architecture"], "causal_ssm_v1")
        self.assertEqual(
            challenger["state_space_contract"],
            "stable_diagonal_causal_scan_v1",
        )
        self.assertFalse(challenger["official_mamba"])
        self.assertTrue(payload["research_only"])
        self.assertEqual(payload["deployment_stage"], "challenger_shadow")
        self.assertFalse(payload["final_trade_decision"])
        self.assertEqual(payload["artifact_schema_version"], 5)
        self.assertEqual(payload["training_symbol"], "EURUSD")
        self.assertFalse(payload["pooled_estimator"])


if __name__ == "__main__":
    unittest.main()
