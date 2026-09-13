from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import torch
from sklearn.base import clone

from app.config import Settings, _resolve_project_root
from app.schemas import TrainRequest
from app.sequence_classifier import TemporalConvClassifier
from app.train import _validate_and_order, train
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


class TemporalConvClassifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        rng = np.random.default_rng(871)
        cls.features = rng.normal(size=(48, 8, 3)).astype(np.float32)
        signal = cls.features[:, -3:, 0].mean(axis=1)
        cls.labels = np.where(signal > 0.25, 1, np.where(signal < -0.25, -1, 0))
        cls.parameters = {
            "sequence_length": 8,
            "feature_count": 3,
            "hidden_channels": 8,
            "levels": 3,
            "kernel_size": 3,
            "dropout": 0.0,
            "epochs": 2,
            "batch_size": 16,
            "learning_rate": 0.002,
            "weight_decay": 0.0,
            "device": "cpu",
            "num_threads": 1,
            "seed": 43,
        }
        cls.model = TemporalConvClassifier(**cls.parameters).fit(
            cls.features.reshape(48, -1),
            cls.labels,
        )

    def test_predict_proba_is_calibration_compatible(self) -> None:
        probabilities = self.model.predict_proba(self.features[:7])
        self.assertEqual(probabilities.shape, (7, 3))
        self.assertTrue(np.isfinite(probabilities).all())
        self.assertTrue(np.all(probabilities >= 0))
        self.assertTrue(np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-6))
        self.assertTrue(self.model.research_only_)
        self.assertFalse(self.model.final_trade_decision_)
        self.assertGreaterEqual(
            self.model.receptive_field_,
            self.model.sequence_length,
        )

    def test_fold_local_normalization_and_seed_are_deterministic(self) -> None:
        copied = clone(TemporalConvClassifier(**self.parameters))
        copied.fit(self.features.reshape(48, -1), self.labels)
        np.testing.assert_allclose(
            copied.feature_mean_,
            self.features.mean(axis=(0, 1)),
            atol=1e-6,
        )
        np.testing.assert_allclose(
            copied.predict_proba(self.features[:9]),
            self.model.predict_proba(self.features[:9]),
            atol=1e-7,
        )

    def test_uniqueness_sample_weights_are_supported_and_validated(self) -> None:
        weighted = clone(TemporalConvClassifier(**self.parameters))
        weighted.fit(
            self.features.reshape(48, -1),
            self.labels,
            sample_weight=np.ones(48, dtype=np.float64),
        )
        np.testing.assert_allclose(
            weighted.predict_proba(self.features[:9]),
            self.model.predict_proba(self.features[:9]),
            atol=1e-7,
        )
        with self.assertRaisesRegex(
            ValueError,
            "TEMPORAL_CNN_SAMPLE_WEIGHT_INVALID",
        ):
            clone(TemporalConvClassifier(**self.parameters)).fit(
                self.features.reshape(48, -1),
                self.labels,
                sample_weight=np.zeros(48),
            )

    def test_joblib_round_trip_preserves_predictions(self) -> None:
        expected = self.model.predict_proba(self.features[:5])
        with tempfile.TemporaryDirectory() as directory:
            artifact = Path(directory) / "tcn.joblib"
            joblib.dump({"model": self.model}, artifact)
            restored = joblib.load(artifact)["model"]
        np.testing.assert_allclose(
            restored.predict_proba(self.features[:5]),
            expected,
            atol=1e-7,
        )
        self.assertEqual(type(restored).__module__, "app.sequence_classifier")

    def test_cuda_training_preference_does_not_pin_inference_host(self) -> None:
        self.model.device = "cuda"
        with patch.object(torch.cuda, "is_available", return_value=False):
            self.assertEqual(self.model._resolve_device(torch), "cpu")
            with self.assertRaisesRegex(
                RuntimeError,
                "TEMPORAL_CNN_CUDA_REQUESTED_BUT_UNAVAILABLE",
            ):
                self.model._resolve_device(torch, for_training=True)

    def test_receptive_field_shorter_than_input_fails_closed(self) -> None:
        model = TemporalConvClassifier(
            sequence_length=64,
            feature_count=3,
            levels=3,
            kernel_size=3,
            epochs=1,
        )
        with self.assertRaisesRegex(
            ValueError,
            "TEMPORAL_CNN_RECEPTIVE_FIELD_SHORTER_THAN_SEQUENCE",
        ):
            model.fit(np.zeros((4, 64 * 3)), np.asarray([-1, 0, 1, 0]))

    def test_config_root_resolver_supports_docker_layout(self) -> None:
        config_file = Path("C:/codex-container/app/config.py")
        self.assertEqual(
            _resolve_project_root(config_file),
            config_file.resolve().parents[1],
        )


class GapSafeSequenceBuilderTests(unittest.TestCase):
    @staticmethod
    def _request(*, purge_bars: int = 4) -> TrainRequest:
        start = datetime(2026, 1, 5, tzinfo=timezone.utc)
        rows: list[tuple[datetime, str, str, float, int]] = []
        # EURUSD has an explicit one-minute gap after minute 2.
        for minute in (0, 1, 2, 4, 5, 6, 7):
            rows.append(
                (
                    start + timedelta(minutes=minute),
                    "EURUSD",
                    "eur-window-a",
                    1.0,
                    (-1, 0, 1)[minute % 3],
                )
            )
        # GBPUSD is continuous and interleaves with EURUSD after sorting.
        for minute in range(8):
            rows.append(
                (
                    start + timedelta(minutes=minute),
                    "GBPUSD",
                    "gbp-window-a",
                    2.0,
                    (-1, 0, 1)[(minute + 1) % 3],
                )
            )
        rows.reverse()
        timestamps = [
            timestamp.isoformat().replace("+00:00", "Z")
            for timestamp, *_ in rows
        ]
        return TrainRequest(
            run_id="gap-safe-tcn",
            model_type="technical_direction_model",
            algorithm="temporal_cnn",
            features=[
                _v7_row(symbol, symbol_code, timestamp.minute)
                for timestamp, symbol, _, symbol_code, _ in rows
            ],
            labels=[label for *_, label in rows],
            timestamps=timestamps,
            symbols=[symbol for _, symbol, *_ in rows],
            sequence_window_ids=[window for _, _, window, *_ in rows],
            sequence_available_times=timestamps,
            sequence_length=3,
            sequence_cadence_seconds=60,
            feature_names=_V7_FEATURE_NAMES,
            state_version=UNIFIED_SYMBOL_AWARE_STATE_VERSION,
            feature_set_version=UNIFIED_SYMBOL_AWARE_STATE_VERSION,
            label_contract={"horizonMinutes": 2},
            purge_bars=purge_bars,
        )

    def test_windows_are_symbol_local_gap_safe_and_target_aligned(self) -> None:
        dataset = _validate_and_order(self._request())
        self.assertEqual(dataset.features.dtype, np.float32)
        self.assertEqual(dataset.input_contract["sequence_length"], 3)
        self.assertEqual(dataset.input_contract["gap_reset_count"], 1)
        self.assertEqual(dataset.input_contract["label_horizon_minutes"], 2)
        self.assertEqual(dataset.input_contract["label_horizon_bars"], 2)
        self.assertEqual(dataset.input_contract["required_embargo_bars"], 4)
        sequences = dataset.features.reshape(
            -1,
            3,
            UNIFIED_SYMBOL_AWARE_FEATURE_COUNT,
        )
        for sequence, symbol in zip(sequences, dataset.symbols or [], strict=True):
            expected_symbol_code = 1.0 if symbol == "EURUSD" else 2.0
            self.assertTrue(np.all(sequence[:, 0] == expected_symbol_code))
            self.assertTrue(np.all(np.diff(sequence[:, 1]) == 1))
        self.assertEqual(
            dataset.input_contract["sequence_sample_count"],
            len(dataset.labels),
        )

    def test_short_purge_fails_closed(self) -> None:
        with self.assertRaisesRegex(
            ValueError,
            "TEMPORAL_CNN_PURGE_MUST_COVER_LOOKBACK_PLUS_LABEL_HORIZON",
        ):
            _validate_and_order(self._request(purge_bars=3))

    def test_injected_settings_supply_sequence_defaults(self) -> None:
        request = self._request()
        request.sequence_length = None
        request.sequence_cadence_seconds = None
        dataset = _validate_and_order(
            request,
            Settings(
                _env_file=None,
                model_tcn_sequence_length=3,
                model_tcn_cadence_seconds=60,
            ),
        )
        self.assertEqual(dataset.input_contract["sequence_length"], 3)
        self.assertEqual(dataset.input_contract["cadence_seconds"], 60)

    def test_purge_converts_minute_horizon_to_sequence_cadence_bars(self) -> None:
        request = self._request(purge_bars=121)
        request.sequence_cadence_seconds = 1
        with self.assertRaisesRegex(
            ValueError,
            "TEMPORAL_CNN_PURGE_MUST_COVER_LOOKBACK_PLUS_LABEL_HORIZON",
        ):
            _validate_and_order(request)

    def test_sequence_requires_explicit_valid_label_horizon(self) -> None:
        missing = self._request()
        missing.label_contract = None
        with self.assertRaisesRegex(
            ValueError,
            "SEQUENCE_LABEL_HORIZON_REQUIRED",
        ):
            _validate_and_order(missing)

        invalid = self._request()
        invalid.label_contract = {"horizonMinutes": 0}
        with self.assertRaisesRegex(
            ValueError,
            "LABEL_HORIZON_MINUTES_INVALID",
        ):
            _validate_and_order(invalid)

    def test_future_available_time_fails_closed(self) -> None:
        request = self._request()
        request.sequence_available_times[0] = (
            datetime.fromisoformat(request.timestamps[0].replace("Z", "+00:00"))
            + timedelta(seconds=1)
        ).isoformat().replace("+00:00", "Z")
        with self.assertRaisesRegex(
            ValueError,
            "SEQUENCE_AVAILABLE_AFTER_DECISION_TIME",
        ):
            _validate_and_order(request)

    def test_full_training_writes_v5_per_symbol_research_artifact_and_checksum(self) -> None:
        start = datetime(2026, 1, 5, tzinfo=timezone.utc)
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
            run_id="tcn-artifact-contract",
            model_type="unified_market_5m",
            algorithm="temporal_cnn",
            features=[
                _v7_row(
                    "EURUSD",
                    float(np.sin(index / 5)),
                    float(np.cos(index / 7)),
                )
                for index in range(count)
            ],
            labels=labels,
            timestamps=timestamps,
            symbols=["EURUSD"] * count,
            training_symbol="EURUSD",
            returns=[
                0.001 if label == 1 else -0.001 if label == -1 else 0.0
                for label in labels
            ],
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
            walk_forward_seeds=[7],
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
                    model_tcn_hidden_channels=4,
                    model_tcn_levels=1,
                    model_tcn_kernel_size=3,
                    model_tcn_dropout=0.0,
                    model_tcn_epochs=1,
                    model_tcn_batch_size=16,
                    model_tcn_device="cpu",
                    model_tcn_num_threads=1,
                ),
            )
            artifact = Path(result.artifact_path)
            payload = joblib.load(artifact)
            checksum = Path(f"{artifact}.sha256")
            self.assertTrue(checksum.is_file())
        self.assertEqual(payload["artifact_schema_version"], 5)
        self.assertEqual(payload["training_symbol"], "EURUSD")
        self.assertFalse(payload["pooled_estimator"])
        self.assertEqual(payload["algorithm"], "temporal_cnn")
        self.assertEqual(payload["input_contract"]["kind"], "causal_sequence")
        self.assertEqual(payload["feature_names"], _V7_FEATURE_NAMES)
        self.assertEqual(payload["feature_count"], 4 * len(_V7_FEATURE_NAMES))
        self.assertTrue(payload["research_only"])
        self.assertEqual(payload["deployment_stage"], "challenger_shadow")
        self.assertFalse(payload["final_trade_decision"])
        self.assertIn(
            "training_loss",
            payload["metadata"]["neural_challenger"]["epoch_curves"],
        )
        self.assertGreaterEqual(
            payload["metadata"]["split"]["embargo_groups"],
            payload["input_contract"]["required_embargo_bars"],
        )


if __name__ == "__main__":
    unittest.main()
