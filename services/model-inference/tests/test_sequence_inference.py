from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import tempfile
from pathlib import Path

import joblib
import numpy as np
from fastapi import HTTPException

from app.config import _resolve_project_root
from app.main import (
    _validate_artifact_payload,
    _sequence_contract,
    _validate_request,
    _validate_sequence_envelope,
    predict,
    settings,
)
from app.neural_classifier import TabMClassifier
from app.patchtst_classifier import PatchTSTLiteClassifier
from app.causal_ssm_classifier import CausalStateSpaceClassifier
from app.schemas import PredictionRequest
from app.sequence_classifier import TemporalConvClassifier


def _request() -> PredictionRequest:
    start = datetime(2026, 1, 5, tzinfo=timezone.utc)
    timestamps = [
        (start + timedelta(minutes=index)).isoformat().replace("+00:00", "Z")
        for index in range(4)
    ]
    return PredictionRequest(
        model_version="tcn-test",
        model_type="technical_direction_model",
        timestamp=timestamps[-1],
        sequence_features=[
            [float(index), float(index + 1)] for index in range(4)
        ],
        sequence_timestamps=timestamps,
        sequence_available_times=timestamps,
        sequence_window_ids=["window-a"] * 4,
        feature_names=["x", "y"],
        feature_set_version="unified-state-v3",
        state_version="unified-state-v3",
    )


def _payload() -> dict[str, object]:
    return {
        "algorithm": "temporal_cnn",
        "model_type": "technical_direction_model",
        "feature_count": 8,
        "feature_names": ["x", "y"],
        "feature_set_version": "unified-state-v3",
        "state_version": "unified-state-v3",
        "input_contract": {
            "version": "causal-sequence-v1",
            "kind": "causal_sequence",
            "layout": "BTF",
            "sequence_length": 4,
            "base_feature_count": 2,
            "flattened_feature_count": 8,
            "cadence_seconds": 60,
            "padding": "none",
            "symbol_local": True,
            "window_local": True,
            "gap_policy": "exact_cadence_reset",
            "normalization": "fold_local_per_base_feature",
            "label_alignment": "sequence_end_index",
            "label_horizon_minutes": 2,
            "label_horizon_bars": 2,
            "required_purge_bars": 5,
            "required_embargo_bars": 5,
            "research_only": True,
            "execution_allowed": False,
        },
    }


class SequenceInferenceValidationTests(unittest.TestCase):
    def test_tabm_requires_checksum_and_research_only_artifact_boundary(self) -> None:
        model = TabMClassifier(device="cpu", num_threads=1)
        model.research_only_ = True
        model.deployment_stage_ = "challenger_shadow"
        model.final_trade_decision_ = False
        payload = {
            "model": model,
            "model_version": "tcn-test",
            "algorithm": "tabm",
            "artifact_schema_version": 3,
            "research_only": True,
            "deployment_stage": "challenger_shadow",
            "final_trade_decision": False,
            "input_contract": None,
        }
        with self.assertRaises(HTTPException) as raised:
            _validate_artifact_payload(payload, _request(), False)
        self.assertEqual(
            raised.exception.detail,
            "TABM_ARTIFACT_CHECKSUM_REQUIRED",
        )

        invalid = {**payload, "research_only": False}
        with self.assertRaises(HTTPException) as raised:
            _validate_artifact_payload(invalid, _request(), True)
        self.assertEqual(
            raised.exception.detail,
            "TABM_RESEARCH_BOUNDARY_INVALID",
        )

        self.assertIs(
            _validate_artifact_payload(payload, _request(), True),
            payload,
        )

    def test_config_root_resolver_supports_docker_layout(self) -> None:
        config_file = Path("C:/codex-container/app/config.py")
        self.assertEqual(
            _resolve_project_root(config_file),
            config_file.resolve().parents[1],
        )

    def test_valid_sequence_uses_base_feature_metadata(self) -> None:
        request = _request()
        _validate_sequence_envelope(request)
        values, feature_names = _validate_request(request, _payload())
        self.assertEqual(values.shape, (1, 4, 2))
        self.assertEqual(feature_names, ["x", "y"])
        self.assertTrue(np.isfinite(values).all())

    def test_gap_is_rejected_before_artifact_load(self) -> None:
        request = _request()
        request.sequence_timestamps[2] = (
            datetime.fromisoformat(
                request.sequence_timestamps[2].replace("Z", "+00:00")
            )
            + timedelta(seconds=15)
        ).isoformat().replace("+00:00", "Z")
        with self.assertRaises(HTTPException) as raised:
            _validate_sequence_envelope(request)
        self.assertEqual(
            raised.exception.detail,
            "SEQUENCE_TIMESTAMPS_NOT_CONTIGUOUS",
        )

    def test_mixed_window_and_future_available_time_are_rejected(self) -> None:
        mixed = _request()
        mixed.sequence_window_ids[-1] = "window-b"
        with self.assertRaises(HTTPException) as raised:
            _validate_sequence_envelope(mixed)
        self.assertEqual(
            raised.exception.detail,
            "SEQUENCE_WINDOW_BOUNDARY_MISMATCH",
        )

        future = _request()
        future.sequence_available_times[1] = (
            datetime.fromisoformat(
                future.sequence_timestamps[1].replace("Z", "+00:00")
            )
            + timedelta(seconds=1)
        ).isoformat().replace("+00:00", "Z")
        with self.assertRaises(HTTPException) as raised:
            _validate_sequence_envelope(future)
        self.assertEqual(
            raised.exception.detail,
            "SEQUENCE_AVAILABLE_AFTER_DECISION_TIME",
        )

    def test_contract_shape_and_cadence_must_match_artifact(self) -> None:
        request = _request()
        bad_shape = _payload()
        bad_shape["input_contract"] = {
            **bad_shape["input_contract"],
            "sequence_length": 5,
            "flattened_feature_count": 10,
            "required_purge_bars": 6,
            "required_embargo_bars": 6,
        }
        with self.assertRaises(HTTPException) as raised:
            _validate_request(request, bad_shape)
        self.assertEqual(raised.exception.detail, "SEQUENCE_SHAPE_MISMATCH")

        bad_cadence = _payload()
        bad_cadence["input_contract"] = {
            **bad_cadence["input_contract"],
            "cadence_seconds": 300,
            "label_horizon_bars": 1,
            "required_purge_bars": 4,
            "required_embargo_bars": 4,
        }
        with self.assertRaises(HTTPException) as raised:
            _validate_request(request, bad_cadence)
        self.assertEqual(raised.exception.detail, "SEQUENCE_CADENCE_MISMATCH")

    def test_flat_and_sequence_inputs_are_mutually_exclusive(self) -> None:
        request = _request()
        request.features = [1.0, 2.0]
        with self.assertRaises(HTTPException) as raised:
            _validate_sequence_envelope(request)
        self.assertEqual(
            raised.exception.detail,
            "EXACTLY_ONE_FEATURE_INPUT_REQUIRED",
        )

    def test_sequence_algorithm_cannot_fall_back_to_flat_contract(self) -> None:
        payload = _payload()
        payload["input_contract"] = None
        with self.assertRaises(HTTPException) as raised:
            _sequence_contract(payload)
        self.assertEqual(
            raised.exception.detail,
            "SEQUENCE_NEURAL_ALGORITHM_CONTRACT_MISMATCH",
        )

        payload = _payload()
        payload["algorithm"] = "lightgbm"
        with self.assertRaises(HTTPException) as raised:
            _sequence_contract(payload)
        self.assertEqual(
            raised.exception.detail,
            "SEQUENCE_NEURAL_ALGORITHM_CONTRACT_MISMATCH",
        )

    def test_sequence_contract_requires_causal_lineage_guards(self) -> None:
        payload = _payload()
        payload["input_contract"] = {
            **payload["input_contract"],
            "symbol_local": False,
        }
        with self.assertRaises(HTTPException) as raised:
            _sequence_contract(payload)
        self.assertEqual(
            raised.exception.detail,
            "ARTIFACT_SEQUENCE_CONTRACT_INVALID",
        )

    def test_sequence_feature_names_are_mandatory(self) -> None:
        request = _request()
        request.feature_names = None
        with self.assertRaises(HTTPException) as raised:
            _validate_request(request, _payload())
        self.assertEqual(
            raised.exception.detail,
            "SEQUENCE_FEATURE_NAMES_REQUIRED",
        )

    def test_sequence_state_versions_are_mandatory(self) -> None:
        request = _request()
        request.state_version = None
        with self.assertRaises(HTTPException) as raised:
            _validate_request(request, _payload())
        self.assertEqual(
            raised.exception.detail,
            "SEQUENCE_STATE_CONTRACT_REQUIRED",
        )

    def test_v4_checksum_artifact_runs_only_as_research_challenger(self) -> None:
        rng = np.random.default_rng(19)
        training = rng.normal(size=(18, 4, 2)).astype(np.float32)
        labels = np.asarray([(-1, 0, 1)[index % 3] for index in range(18)])
        model = TemporalConvClassifier(
            sequence_length=4,
            feature_count=2,
            hidden_channels=4,
            levels=1,
            kernel_size=3,
            dropout=0,
            epochs=1,
            batch_size=6,
            device="cpu",
            num_threads=1,
            seed=5,
        ).fit(training, labels)
        request = _request()
        with tempfile.TemporaryDirectory() as directory:
            artifact = Path(directory) / f"{request.model_version}.joblib"
            payload = {
                **_payload(),
                "artifact_schema_version": 4,
                "model": model,
                "model_version": request.model_version,
                "algorithm": "temporal_cnn",
                "research_only": True,
                "deployment_stage": "challenger_shadow",
                "final_trade_decision": False,
                "label_classes": [-1, 0, 1],
                "decision_threshold": 0.0,
            }
            joblib.dump(payload, artifact)
            digest = sha256(artifact.read_bytes()).hexdigest()
            Path(f"{artifact}.sha256").write_text(
                f"{digest}  {artifact.name}\n",
                encoding="ascii",
            )
            previous = settings.model_artifacts_dir
            settings.model_artifacts_dir = directory
            try:
                result = predict(request)
            finally:
                settings.model_artifacts_dir = previous
        self.assertEqual(result.algorithm, "temporal_cnn")
        self.assertEqual(result.features_used, 8)
        self.assertAlmostEqual(sum(result.probabilities.values()), 1.0)
        self.assertEqual(
            result.lineage["input_contract"]["version"],
            "causal-sequence-v1",
        )

    def test_patchtst_uses_same_checked_sequence_artifact_contract(self) -> None:
        rng = np.random.default_rng(23)
        training = rng.normal(size=(18, 4, 2)).astype(np.float32)
        labels = np.asarray([(-1, 0, 1)[index % 3] for index in range(18)])
        model = PatchTSTLiteClassifier(
            sequence_length=4,
            feature_count=2,
            patch_length=2,
            patch_stride=2,
            d_model=4,
            n_heads=2,
            encoder_layers=1,
            feedforward_multiplier=2,
            dropout=0,
            epochs=1,
            batch_size=6,
            device="cpu",
            num_threads=1,
            seed=7,
        ).fit(training, labels)
        request = _request()
        request.model_version = "patchtst-test"
        with tempfile.TemporaryDirectory() as directory:
            artifact = Path(directory) / f"{request.model_version}.joblib"
            joblib.dump(
                {
                    **_payload(),
                    "artifact_schema_version": 4,
                    "model": model,
                    "model_version": request.model_version,
                    "algorithm": "patchtst",
                    "research_only": True,
                    "deployment_stage": "challenger_shadow",
                    "final_trade_decision": False,
                    "label_classes": [-1, 0, 1],
                    "decision_threshold": 0.0,
                },
                artifact,
            )
            digest = sha256(artifact.read_bytes()).hexdigest()
            Path(f"{artifact}.sha256").write_text(
                f"{digest}  {artifact.name}\n",
                encoding="ascii",
            )
            previous = settings.model_artifacts_dir
            settings.model_artifacts_dir = directory
            try:
                result = predict(request)
            finally:
                settings.model_artifacts_dir = previous
        self.assertEqual(result.algorithm, "patchtst")
        self.assertEqual(result.features_used, 8)
        self.assertAlmostEqual(sum(result.probabilities.values()), 1.0)

    def test_causal_ssm_uses_same_checked_sequence_artifact_contract(self) -> None:
        rng = np.random.default_rng(29)
        training = rng.normal(size=(18, 4, 2)).astype(np.float32)
        labels = np.asarray([(-1, 0, 1)[index % 3] for index in range(18)])
        model = CausalStateSpaceClassifier(
            sequence_length=4,
            feature_count=2,
            d_model=4,
            d_state=4,
            layers=1,
            feedforward_multiplier=2,
            dropout=0,
            epochs=1,
            batch_size=6,
            device="cpu",
            num_threads=1,
            seed=11,
        ).fit(training, labels)
        request = _request()
        request.model_version = "causal-ssm-test"
        with tempfile.TemporaryDirectory() as directory:
            artifact = Path(directory) / f"{request.model_version}.joblib"
            joblib.dump(
                {
                    **_payload(),
                    "artifact_schema_version": 4,
                    "model": model,
                    "model_version": request.model_version,
                    "algorithm": "causal_ssm",
                    "research_only": True,
                    "deployment_stage": "challenger_shadow",
                    "final_trade_decision": False,
                    "label_classes": [-1, 0, 1],
                    "decision_threshold": 0.0,
                },
                artifact,
            )
            digest = sha256(artifact.read_bytes()).hexdigest()
            Path(f"{artifact}.sha256").write_text(
                f"{digest}  {artifact.name}\n",
                encoding="ascii",
            )
            previous = settings.model_artifacts_dir
            settings.model_artifacts_dir = directory
            try:
                result = predict(request)
            finally:
                settings.model_artifacts_dir = previous
        self.assertEqual(result.algorithm, "causal_ssm")
        self.assertEqual(result.features_used, 8)
        self.assertAlmostEqual(sum(result.probabilities.values()), 1.0)


if __name__ == "__main__":
    unittest.main()
