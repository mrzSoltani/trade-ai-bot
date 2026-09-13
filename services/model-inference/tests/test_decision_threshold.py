import unittest
import tempfile
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
from fastapi import HTTPException

from app.main import (
    SIGNED_DIRECTION_THRESHOLD_CONTRACT,
    _artifact,
    _artifact_decision_threshold,
    _apply_decision_threshold,
    _clear_artifact_cache,
    _normalize_probabilities,
    _ood_diagnostic,
    _probability_uncertainty,
    _uncertainty_abstention_reasons,
    settings,
)
from app.schemas import PredictionRequest


class InferenceDecisionThresholdTests(unittest.TestCase):
    def setUp(self) -> None:
        _clear_artifact_cache()

    def tearDown(self) -> None:
        _clear_artifact_cache()

    @staticmethod
    def _write_checksum(artifact: Path) -> None:
        digest = sha256(artifact.read_bytes()).hexdigest()
        Path(f"{artifact}.sha256").write_text(
            f"{digest}  {artifact.name}\n",
            encoding="ascii",
        )

    def test_artifact_checksum_mismatch_fails_before_joblib_load(self) -> None:
        previous_directory = settings.model_artifacts_dir
        try:
            with tempfile.TemporaryDirectory() as directory:
                settings.model_artifacts_dir = directory
                artifact = Path(directory) / "corrupt-test.joblib"
                joblib.dump({"model": object()}, artifact)
                Path(f"{artifact}.sha256").write_text(
                    f"{'0' * 64}  {artifact.name}\n",
                    encoding="ascii",
                )
                with self.assertRaises(HTTPException) as raised:
                    _artifact(
                        PredictionRequest(
                            model_version="corrupt-test",
                            features=[0.0],
                        )
                    )
                self.assertEqual(
                    raised.exception.detail,
                    "MODEL_ARTIFACT_CHECKSUM_MISMATCH",
                )
        finally:
            settings.model_artifacts_dir = previous_directory

    def test_verified_artifact_load_is_reused_from_lru_cache(self) -> None:
        previous_directory = settings.model_artifacts_dir
        try:
            with tempfile.TemporaryDirectory() as directory:
                settings.model_artifacts_dir = directory
                artifact = Path(directory) / "cache-hit.joblib"
                joblib.dump({"model": object(), "marker": "initial"}, artifact)
                self._write_checksum(artifact)
                request = PredictionRequest(model_version="cache-hit", features=[0.0])

                with (
                    patch("app.main.joblib.load", wraps=joblib.load) as load,
                    patch("app.main.sha256", wraps=sha256) as checksum,
                ):
                    first = _artifact(request)
                    second = _artifact(request)

                self.assertEqual(load.call_count, 1)
                self.assertEqual(checksum.call_count, 1)
                self.assertIs(first, second)
                self.assertEqual(second["marker"], "initial")
        finally:
            settings.model_artifacts_dir = previous_directory

    def test_artifact_rewrite_invalidates_verified_cache_entry(self) -> None:
        previous_directory = settings.model_artifacts_dir
        try:
            with tempfile.TemporaryDirectory() as directory:
                settings.model_artifacts_dir = directory
                artifact = Path(directory) / "cache-rewrite.joblib"
                joblib.dump({"model": object(), "marker": "before"}, artifact)
                self._write_checksum(artifact)
                request = PredictionRequest(
                    model_version="cache-rewrite",
                    features=[0.0],
                )

                with (
                    patch("app.main.joblib.load", wraps=joblib.load) as load,
                    patch("app.main.sha256", wraps=sha256) as checksum,
                ):
                    first = _artifact(request)
                    joblib.dump(
                        {
                            "model": object(),
                            "marker": "after-rewrite-with-a-different-size",
                        },
                        artifact,
                    )
                    self._write_checksum(artifact)
                    second = _artifact(request)

                self.assertEqual(load.call_count, 2)
                self.assertEqual(checksum.call_count, 2)
                self.assertEqual(first["marker"], "before")
                self.assertEqual(
                    second["marker"],
                    "after-rewrite-with-a-different-size",
                )
        finally:
            settings.model_artifacts_dir = previous_directory

    def test_abstains_when_directional_edge_is_too_small(self) -> None:
        prediction, abstained = _apply_decision_threshold(
            {"-1": 0.20, "0": 0.35, "1": 0.45},
            1,
            0.15,
        )
        self.assertEqual(prediction, 0)
        self.assertTrue(abstained)

    def test_keeps_clear_direction(self) -> None:
        prediction, abstained = _apply_decision_threshold(
            {"-1": 0.65, "0": 0.20, "1": 0.15},
            -1,
            0.15,
        )
        self.assertEqual(prediction, -1)
        self.assertFalse(abstained)

    def test_signed_threshold_matches_training_direction_margin(self) -> None:
        threshold = _artifact_decision_threshold(
            {
                "decision_threshold": -0.31,
                "decision_threshold_contract": (
                    SIGNED_DIRECTION_THRESHOLD_CONTRACT
                ),
                "label_classes": [-1, 0, 1],
            }
        )
        prediction, abstained = _apply_decision_threshold(
            {"-1": 0.20, "0": 0.55, "1": 0.25},
            0,
            threshold,
        )
        self.assertAlmostEqual(threshold, -0.31)
        self.assertEqual(prediction, 1)
        self.assertFalse(abstained)

    def test_legacy_artifact_threshold_behavior_is_backward_compatible(self) -> None:
        self.assertEqual(
            _artifact_decision_threshold({"decision_threshold": 0.15}),
            0.15,
        )
        # A historical artifact never declared signed-margin semantics, so an
        # unexpected negative value retains the old fail-closed clamp.
        self.assertEqual(
            _artifact_decision_threshold({"decision_threshold": -0.31}),
            0.0,
        )

    def test_signed_threshold_contract_fails_closed_on_wrong_labels(self) -> None:
        with self.assertRaises(HTTPException) as raised:
            _artifact_decision_threshold(
                {
                    "decision_threshold": -0.31,
                    "decision_threshold_contract": (
                        SIGNED_DIRECTION_THRESHOLD_CONTRACT
                    ),
                    "label_classes": [0, 1],
                }
            )
        self.assertEqual(
            raised.exception.detail,
            "ARTIFACT_DECISION_THRESHOLD_CONTRACT_INVALID",
        )

    def test_probability_uncertainty_is_bounded(self) -> None:
        entropy, margin = _probability_uncertainty(
            {"-1": 1 / 3, "0": 1 / 3, "1": 1 / 3}
        )
        self.assertAlmostEqual(entropy, 1.0)
        self.assertAlmostEqual(margin, 0.0)
        clear_entropy, clear_margin = _probability_uncertainty(
            {"-1": 0.01, "0": 0.01, "1": 0.98}
        )
        self.assertLess(clear_entropy, entropy)
        self.assertGreater(clear_margin, margin)

    def test_probabilities_are_normalized_and_invalid_values_fail(self) -> None:
        normalized = _normalize_probabilities(
            np.asarray([0.2, 0.3, 0.500000001])
        )
        self.assertAlmostEqual(float(normalized.sum()), 1.0)
        with self.assertRaises(HTTPException):
            _normalize_probabilities(np.asarray([-0.1, 0.4, 0.7]))

    def test_ood_reference_is_fail_closed(self) -> None:
        score, is_ood = _ood_diagnostic(
            {
                "ood_reference_mean": [0.0, 0.0],
                "ood_reference_scale": [1.0, 1.0],
                "ood_distance_threshold": 2.0,
            },
            np.asarray([[3.0, 3.0]]),
        )
        self.assertAlmostEqual(score, 3.0)
        self.assertTrue(is_ood)
        with self.assertRaises(HTTPException):
            _ood_diagnostic(
                {"ood_reference_mean": [0.0, 0.0]},
                np.asarray([[0.0, 0.0]]),
            )

    def test_uncertainty_gate_can_force_no_trade(self) -> None:
        reasons = _uncertainty_abstention_reasons(
            payload={
                "minimum_confidence": 0.6,
                "maximum_normalized_entropy": 0.7,
                "minimum_probability_margin": 0.2,
                "maximum_ensemble_disagreement": 0.1,
            },
            confidence=0.5,
            normalized_entropy=0.9,
            probability_margin=0.05,
            ensemble_disagreement=0.2,
            out_of_distribution=True,
        )
        self.assertEqual(
            set(reasons),
            {
                "CONFIDENCE_BELOW_MINIMUM",
                "PREDICTIVE_ENTROPY_TOO_HIGH",
                "PROBABILITY_MARGIN_TOO_SMALL",
                "ENSEMBLE_DISAGREEMENT_TOO_HIGH",
                "OUT_OF_DISTRIBUTION",
            },
        )


if __name__ == "__main__":
    unittest.main()
