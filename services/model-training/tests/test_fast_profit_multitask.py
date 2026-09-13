from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import joblib
import numpy as np

from app.config import Settings
from app.schemas import TrainRequest
from app.sequence_classifier import TemporalConvClassifier
from app.train import _evaluate_fast_profit_auxiliary, _validate_and_order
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


def _v7_row(symbol: str, seed: float) -> list[float]:
    prefix_count = (
        UNIFIED_SYMBOL_AWARE_FEATURE_COUNT - len(UNIFIED_IDENTITY_FEATURE_NAMES)
    )
    return [seed] + [0.0] * (prefix_count - 1) + list(expected_identity(symbol))


class FastProfitMultiTaskClassifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        rng = np.random.default_rng(712)
        cls.features = rng.normal(size=(42, 8, 3)).astype(np.float32)
        score = cls.features[:, -2:, 0].mean(axis=1)
        cls.labels = np.where(score > 0.15, 1, np.where(score < -0.15, -1, 0))
        bars = np.resize(np.asarray([0, 1, 2, 3, 4, 5]), len(cls.features))
        direction = np.where(
            bars == 0,
            0,
            np.where(np.arange(len(bars)) % 2 == 0, 1, -1),
        )
        cls.auxiliary = {
            "fast_profit_bars_to_1r": bars,
            "fast_profit_bars_to_1p5r": np.where(
                bars == 0,
                0,
                np.minimum(5, bars + 1),
            ),
            "fast_profit_bars_to_2r": np.where(
                bars == 0,
                0,
                np.minimum(5, bars + 2),
            ),
            "fast_profit_direction": direction,
            "max_favorable_move_r": np.where(bars == 0, 0.2, 1 + bars / 5),
            "max_adverse_move_r": np.where(bars == 0, 0.8, 0.25),
        }

    def _model(self) -> TemporalConvClassifier:
        return TemporalConvClassifier(
            sequence_length=8,
            feature_count=3,
            hidden_channels=8,
            levels=2,
            kernel_size=3,
            dropout=0,
            epochs=2,
            batch_size=14,
            learning_rate=0.003,
            class_weight="sqrt_balanced",
            pretrain_epochs=1,
            pretrain_mask_ratio=0.2,
            auxiliary_loss_weight=0.35,
            device="cpu",
            num_threads=1,
            seed=91,
        )

    def test_shared_encoder_trains_main_and_fast_profit_heads(self) -> None:
        model = self._model().fit(
            self.features,
            self.labels,
            auxiliary_targets=self.auxiliary,
        )
        main = model.predict_proba(self.features[:7])
        auxiliary = model.predict_auxiliary(self.features[:7])

        self.assertEqual(main.shape, (7, len(np.unique(self.labels))))
        np.testing.assert_allclose(main.sum(axis=1), 1, atol=1e-6)
        self.assertEqual(
            auxiliary["contract_version"],
            "fast-profit-multitask-sequence-v1",
        )
        self.assertEqual(auxiliary["target_cdf_1r"].shape, (7, 5))
        self.assertEqual(auxiliary["event_probabilities"].shape, (7, 3))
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
        for suffix in ("1r", "1p5r", "2r"):
            np.testing.assert_allclose(
                np.cumsum(
                    auxiliary[f"first_arrival_probabilities_{suffix}"][:, 1:],
                    axis=1,
                ),
                auxiliary[f"target_cdf_{suffix}"],
                atol=1e-12,
            )
        self.assertTrue(
            np.all((auxiliary["expected_bars_to_1r"] >= 1))
        )
        self.assertTrue(
            np.all((auxiliary["expected_bars_to_1r"] <= 6))
        )
        self.assertEqual(len(model.pretraining_loss_history_), 1)
        self.assertEqual(len(model.total_loss_history_), 2)
        self.assertEqual(
            set(model.auxiliary_loss_history_),
            {
                "tradeability",
                "fast_profit_direction",
                "fast_profit_bars_to_1r",
                "fast_profit_bars_to_1p5r",
                "fast_profit_bars_to_2r",
                "max_favorable_move_r",
                "max_adverse_move_r",
                "cdf_hierarchy_consistency",
            },
        )
        self.assertTrue(
            all(
                0 <= value <= 1
                for value in model.auxiliary_loss_history_[
                    "cdf_hierarchy_consistency"
                ]
            )
        )
        self.assertEqual(
            model.fast_profit_auxiliary_contract_["cdf_hierarchy"]["version"],
            "fast-profit-nested-cdf-hierarchy-v1",
        )
        self.assertEqual(
            auxiliary["cdf_hierarchy_contract_version"],
            "fast-profit-nested-cdf-hierarchy-v1",
        )
        self.assertFalse(model.fast_profit_auxiliary_contract_["symbol_aware"])
        self.assertFalse(
            model.fast_profit_auxiliary_contract_["xau_six_dollar_loss_authority"]
        )

    def test_multitask_artifact_round_trip_preserves_auxiliary_predictions(self) -> None:
        model = self._model().fit(
            self.features,
            self.labels,
            auxiliary_targets=self.auxiliary,
        )
        expected = model.predict_auxiliary(self.features[:3])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "multitask.joblib"
            joblib.dump({"model": model}, path)
            restored = joblib.load(path)["model"]
            actual = restored.predict_auxiliary(self.features[:3])
        np.testing.assert_allclose(
            actual["target_cdf_1r"],
            expected["target_cdf_1r"],
            atol=1e-7,
        )
        np.testing.assert_allclose(
            actual["mfe_r"],
            expected["mfe_r"],
            atol=1e-7,
        )

    def test_inconsistent_direction_and_arrival_is_rejected(self) -> None:
        invalid = {name: np.asarray(values).copy() for name, values in self.auxiliary.items()}
        invalid["fast_profit_direction"][0] = 1
        with self.assertRaisesRegex(
            ValueError,
            "FAST_PROFIT_DIRECTION_ACTIVITY_MISMATCH",
        ):
            self._model().fit(
                self.features,
                self.labels,
                auxiliary_targets=invalid,
            )


class FastProfitSequenceContractTests(unittest.TestCase):
    def _request(self, horizon: int = 5) -> TrainRequest:
        count = 14
        start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        timestamps = [
            (start + timedelta(minutes=index)).isoformat()
            for index in range(count)
        ]
        bars = [index % 6 for index in range(count)]
        direction = [0 if value == 0 else (-1 if index % 2 else 1)
                     for index, value in enumerate(bars)]
        return TrainRequest(
            run_id="fast-profit-contract",
            model_type="unified_market_5m",
            algorithm="temporal_cnn",
            features=[
                _v7_row("XAUUSD", float(index)) for index in range(count)
            ],
            labels=[(-1, 0, 1)[index % 3] for index in range(count)],
            timestamps=timestamps,
            symbols=["XAUUSD"] * count,
            training_symbol="XAUUSD",
            sequence_window_ids=["xau-session"] * count,
            sequence_available_times=timestamps,
            feature_names=_V7_FEATURE_NAMES,
            state_version=UNIFIED_SYMBOL_AWARE_STATE_VERSION,
            feature_set_version=UNIFIED_SYMBOL_AWARE_STATE_VERSION,
            sequence_length=3,
            sequence_cadence_seconds=60,
            purge_bars=3 - 1 + horizon,
            purge_gap_samples=3 - 1 + horizon,
            label_contract={"horizonMinutes": horizon},
            auxiliary_targets={
                "contract_version": "fast-profit-multitask-sequence-v2",
                "fast_profit_bars_to_0p5r": [
                    0 if value == 0 else max(1, value - 1) for value in bars
                ],
                "fast_profit_bars_to_1r": bars,
                "fast_profit_bars_to_1p5r": [
                    0 if value == 0 else min(5, value + 1) for value in bars
                ],
                "fast_profit_bars_to_2r": [
                    0 if value == 0 else min(5, value + 2) for value in bars
                ],
                "fast_profit_direction": direction,
                "max_favorable_move_r": [value / 2 for value in bars],
                "max_adverse_move_r": [0.3] * count,
            },
        )

    def test_sequence_builder_aligns_auxiliary_targets_to_window_end(self) -> None:
        dataset = _validate_and_order(
            self._request(),
            Settings(model_tcn_sequence_length=3),
        )
        self.assertIsNotNone(dataset.auxiliary_targets)
        self.assertEqual(len(dataset.features), 12)
        self.assertEqual(
            dataset.auxiliary_targets["fast_profit_bars_to_1r"].tolist(),
            [index % 6 for index in range(2, 14)],
        )
        self.assertEqual(
            dataset.auxiliary_targets["fast_profit_bars_to_0p5r"].tolist(),
            [
                0 if index % 6 == 0 else max(1, (index % 6) - 1)
                for index in range(2, 14)
            ],
        )
        self.assertEqual(
            dataset.input_contract["fast_profit_auxiliary"]["target_alignment"],
            "sequence_end_index",
        )
        model = TemporalConvClassifier(
            sequence_length=3,
            feature_count=UNIFIED_SYMBOL_AWARE_FEATURE_COUNT,
            hidden_channels=4,
            levels=1,
            kernel_size=2,
            dropout=0,
            epochs=1,
            batch_size=6,
            device="cpu",
            num_threads=1,
        ).fit(
            dataset.features,
            dataset.encoded_labels,
            auxiliary_targets={
                name: values
                for name, values in dataset.auxiliary_targets.items()
                if name != "fast_profit_bars_to_0p5r"
            },
        )
        metrics = _evaluate_fast_profit_auxiliary(
            model,
            dataset,
            slice(0, 6),
            "test_aux",
        )
        self.assertIn("test_aux_tradeability_brier", metrics)
        self.assertIn("test_aux_cdf_bar_5_brier", metrics)

    def test_auxiliary_contract_rejects_non_five_minute_head(self) -> None:
        with self.assertRaisesRegex(
            ValueError,
            "UNIFIED_HORIZON_CONTRACT_MISMATCH",
        ):
            _validate_and_order(self._request(horizon=15), Settings())


if __name__ == "__main__":
    unittest.main()
