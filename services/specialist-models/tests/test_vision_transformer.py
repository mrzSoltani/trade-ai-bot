from __future__ import annotations

from copy import deepcopy
import json
import unittest
from datetime import datetime, timedelta, timezone

import numpy as np

from app.causal_specialists import _canonical_hash
from app.stable_inference import run_stable_specialist_inference
from app.vision_transformer import (
    SHARP_EPISODE_CONTEXT_CONTRACT,
    SHARP_EPISODE_DEFINITION,
    SHARP_EPISODE_FEATURE_CONTRACT,
    SHARP_EPISODE_FEATURE_NAMES,
    SHARP_EPISODE_OUTCOMES,
    VISION_V2_ARTIFACT_CONTRACT,
    VISION_V2_INPUT_CONTRACT,
    named_candlestick_patterns,
    numpy_sharp_episode_forward,
    portable_checksum,
    sharp_episode_proof_contract,
    sharp_episode_features,
    sharp_episode_outcome,
    train_tiny_vit,
)


class TrainableCandlestickVisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        rng = np.random.default_rng(9)
        cls.images = rng.normal(0, .2, size=(240, 3, 32, 64)).astype(np.float32)
        cls.raw = rng.normal(size=(240, 38)).astype(np.float32)
        score = cls.images[:, 0, 12:20, -8:].mean(axis=(1, 2)) + .2 * cls.raw[:, 0]
        cls.labels = np.where(score > .03, 1, np.where(score < -.03, -1, 0)).astype(np.int64)
        cls.long_returns = np.where(cls.labels > 0, .001, -.0005)
        cls.short_returns = np.where(cls.labels < 0, .001, -.0005)
        cls.costs = np.full(240, .00005)
        cls.sharp_targets = np.arange(240, dtype=np.int64) % 4
        cls.weights, cls.probabilities, cls.attention, cls.fit = train_tiny_vit(
            cls.images, cls.raw, cls.labels, cls.long_returns, cls.short_returns,
            cls.costs, np.arange(0, 180), np.arange(180, 240), seed=19, epochs=4,
            sharp_episode_targets=cls.sharp_targets,
        )

    def test_patch_and_attention_are_really_trainable_and_portable(self) -> None:
        self.assertTrue(self.fit["patchProjectionUpdated"])
        self.assertGreater(self.fit["trainableParameterCount"], 1_000)
        self.assertEqual(self.probabilities.shape, (240, 3))
        self.assertEqual(self.attention.shape, (240, 32))
        np.testing.assert_allclose(self.probabilities.sum(axis=1), 1, atol=1e-8)
        np.testing.assert_allclose(self.attention.sum(axis=1), 1, atol=1e-8)

    def test_no_trade_validation_selection_is_json_safe(self) -> None:
        images = self.images[:80]
        raw = self.raw[:80]
        labels = np.zeros(80, dtype=np.int64)
        zeros = np.zeros(80, dtype=np.float64)
        _, probabilities, attention, fit = train_tiny_vit(
            images, raw, labels, zeros, zeros, zeros,
            np.arange(0, 60), np.arange(60, 80), seed=23, epochs=4,
        )
        self.assertIsNone(fit["bestValidationNetReturn"])
        self.assertFalse(fit["validationSelectionAvailable"])
        json.dumps(fit, allow_nan=False)
        np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-8)
        np.testing.assert_allclose(attention.sum(axis=1), 1, atol=1e-8)

    def test_named_patterns_are_scale_invariant_explanations(self) -> None:
        opens = np.asarray([10.0, 10.2, 10.0])
        closes = np.asarray([10.2, 10.0, 10.01])
        highs = np.asarray([10.25, 10.25, 10.015])
        lows = np.asarray([9.95, 9.95, 9.6])
        first = named_candlestick_patterns(opens, highs, lows, closes)
        second = named_candlestick_patterns(opens * 100, highs * 100, lows * 100, closes * 100)
        self.assertEqual(first, second)
        self.assertEqual(first["hammer"], 1.0)

    def test_sharp_detector_fires_once_and_outcomes_are_future_only(self) -> None:
        opens = np.full(23, 100.0)
        closes = opens.copy()
        highs = np.full(23, 100.5)
        lows = np.full(23, 99.5)
        volumes = np.full(23, 100.0)
        opens[-2:], closes[-2:] = [100.0, 101.0], [101.0, 102.0]
        highs[-2:], lows[-2:] = [101.1, 102.1], [99.9, 100.9]

        features, descriptor = sharp_episode_features(
            opens, highs, lows, closes, volumes
        )
        self.assertIsNotNone(descriptor)
        assert descriptor is not None
        self.assertEqual(descriptor["direction"], "up")
        self.assertEqual(descriptor["consecutiveBars"], 2)
        self.assertTrue(descriptor["breakoutPrior20"])
        self.assertEqual(features[0], 1.0)
        self.assertEqual(features[1], 1.0)

        # Efficiency uses summed intrabar high-low ranges. A genuine gap
        # contributes to total displacement but not those ranges, so the
        # documented descriptor can legitimately exceed one.
        gap_opens = opens.copy()
        gap_closes = closes.copy()
        gap_highs = highs.copy()
        gap_lows = lows.copy()
        gap_opens[-1], gap_closes[-1] = 101.5, 102.5
        gap_highs[-1], gap_lows[-1] = 102.6, 101.4
        _, gap_descriptor = sharp_episode_features(
            gap_opens, gap_highs, gap_lows, gap_closes, volumes
        )
        self.assertIsNotNone(gap_descriptor)
        assert gap_descriptor is not None
        self.assertGreater(gap_descriptor["efficiency"], 1.0)

        self.assertIsNone(sharp_episode_features(
            opens[:-1], highs[:-1], lows[:-1], closes[:-1], volumes[:-1]
        )[1])

        extended_opens = np.append(opens, 102.0)
        extended_closes = np.append(closes, 103.0)
        extended_highs = np.append(highs, 103.1)
        extended_lows = np.append(lows, 101.9)
        extended_volumes = np.append(volumes, 100.0)
        self.assertIsNone(sharp_episode_features(
            extended_opens, extended_highs, extended_lows,
            extended_closes, extended_volumes,
        )[1])

        continuation = sharp_episode_outcome(
            descriptor, 102.0,
            np.full(5, 102.9), np.full(5, 101.9), np.full(5, 102.8),
        )
        self.assertEqual(continuation["outcome"], "continuation")
        self.assertEqual(continuation["firstPassage"], "continuation")

        adverse_highs = np.full(5, 102.1)
        adverse_lows = np.full(5, 101.0)
        adverse_closes = np.full(5, 101.1)
        trap = sharp_episode_outcome(
            descriptor, 102.0, adverse_highs, adverse_lows, adverse_closes
        )
        self.assertEqual(trap["outcome"], "trap")
        self.assertEqual(trap["firstPassage"], "reversal")
        reversal_descriptor = {**descriptor, "breakoutPrior20": False}
        reversal = sharp_episode_outcome(
            reversal_descriptor, 102.0,
            adverse_highs, adverse_lows, adverse_closes,
        )
        self.assertEqual(reversal["outcome"], "reversal")

        ambiguous = sharp_episode_outcome(
            descriptor, 102.0,
            np.full(5, 102.9), np.full(5, 101.0), np.full(5, 102.0),
        )
        self.assertEqual(ambiguous["outcome"], "stalled")
        self.assertEqual(ambiguous["firstPassage"], "ambiguous")

    def test_auxiliary_sharp_head_is_trainable_and_portable(self) -> None:
        evidence = self.fit["sharpEpisodeHead"]
        self.assertTrue(evidence["trained"])
        self.assertEqual(evidence["trainSamples"], 180)
        self.assertEqual(sum(evidence["trainClassCounts"].values()), 180)
        probabilities = numpy_sharp_episode_forward(
            self.images[:7], self.raw[:7], {"weights": self.weights}
        )
        self.assertIsNotNone(probabilities)
        assert probabilities is not None
        self.assertEqual(probabilities.shape, (7, 4))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-8)
        self.assertTrue(np.all(np.isfinite(probabilities)))

    def _sharp_stable_case(self) -> tuple[dict, dict]:
        weights = deepcopy(self.weights)
        head1 = np.asarray(weights["head1_w"], dtype=np.float64)
        weights["head1_w"] = np.vstack(
            (head1, np.zeros((len(SHARP_EPISODE_FEATURE_NAMES), head1.shape[1])))
        ).tolist()
        weights["raw_mean"] = [
            *weights["raw_mean"], *([0.0] * len(SHARP_EPISODE_FEATURE_NAMES))
        ]
        weights["raw_scale"] = [
            *weights["raw_scale"], *([1.0] * len(SHARP_EPISODE_FEATURE_NAMES))
        ]
        core = {
            "contractVersion": VISION_V2_ARTIFACT_CONTRACT,
            "algorithm": "candlestick_vision",
            "symbol": "EURUSD",
            "contextLength": 64,
            "horizon": 5,
            "sampleStride": 2,
            "architecture": "causal_trainable_tiny_vit_sharp_episode_multitask_v3",
            "weights": weights,
            "rawFeatureCount": 38 + len(SHARP_EPISODE_FEATURE_NAMES),
            "sharpEpisodeFeatureContractVersion": SHARP_EPISODE_FEATURE_CONTRACT,
            "sharpEpisodeFeatureNames": list(SHARP_EPISODE_FEATURE_NAMES),
            "sharpEpisodeOutcomeHead": {
                "enabled": True,
                "labels": list(SHARP_EPISODE_OUTCOMES),
                "contextContractVersion": SHARP_EPISODE_CONTEXT_CONTRACT,
                "definitionVersion": SHARP_EPISODE_DEFINITION,
                "proofContract": sharp_episode_proof_contract(),
                "classificationValueProven": False,
                "outcomeFieldsAreTargetOnly": True,
                "promotionAuthority": False,
                "executionAuthority": False,
            },
            "classExpectedReturns": [-.0004, 0.0, .0006],
            "supervisionContractVersion": "vision-unified-supervision-v1",
            "supervisionChecksum": "a" * 64,
        }
        checksum = portable_checksum(core)
        version = f"candlestick-tiny-vit-v2-{checksum[:16]}"
        payload = {**core, "modelChecksum": checksum, "modelVersion": version}
        artifact = {**payload, "artifactChecksum": _canonical_hash(payload)}

        start = datetime(2026, 1, 5, tzinfo=timezone.utc)
        clocks = [
            (start + timedelta(minutes=index)).isoformat().replace("+00:00", "Z")
            for index in range(100)
        ]
        opens = np.linspace(1.10, 1.101, 100)
        closes = opens.copy()
        closes[:98] += np.sin(np.arange(98) / 7) * .00002
        opens[98] = closes[97]
        closes[98] = opens[98] + .001
        opens[99] = closes[98]
        closes[99] = opens[99] + .001
        highs = np.maximum(opens, closes) + .0001
        lows = np.minimum(opens, closes) - .0001
        latest = start + timedelta(minutes=100)
        contract = {
            "symbol": "EURUSD", "timeframe": "M1",
            "timestamp": latest.isoformat().replace("+00:00", "Z"),
            "horizonMinutes": 5,
            "labelContractVersion": "cost_adjusted_first_passage_next_open_min_2R_net_1R_net_v3",
            "feedbackContractVersion": "cost_adjusted_first_passage_feedback_v1",
            "fillPolicy": "next_m1_open_after_decision_v1",
            "costModelVersion": "spread_plus_max_25pct_spread_3pct_risk_v1",
            "transactionCost": .00005, "riskDistance": .001,
            "targetDistance": .0022, "minimumRiskReward": 2,
        }
        source = {
            "algorithm": "candlestick_vision", "symbol": "EURUSD",
            "modelVersion": version, "modelType": "candlestick_tiny_vit_5m",
            "architecture": core["architecture"],
            "inputContract": {
                "pointInTimeSafe": True, "version": VISION_V2_INPUT_CONTRACT
            },
            "artifactLineage": {}, "portableArtifact": artifact,
        }
        request = {
            "operation": "specialist_stable_inference_bundle",
            "now": (latest + timedelta(seconds=10)).isoformat().replace("+00:00", "Z"),
            "maxStateAgeSeconds": 180,
            "assets": [{
                "symbol": "EURUSD", "timestamps": clocks,
                "opens": opens.tolist(), "closes": closes.tolist(),
                "highs": highs.tolist(), "lows": lows.tolist(),
                "tickVolumes": (100 + np.arange(100) % 20).tolist(),
            }],
            "decisionContracts": {"EURUSD": contract},
            "artifacts": [source],
        }
        return request, artifact

    def test_stable_sharp_probability_preserves_artifact_proof_verdict(self) -> None:
        request, artifact = self._sharp_stable_case()
        result = run_stable_specialist_inference(request)
        output = result["outputs"][0]
        self.assertEqual(output["status"], "predicted", output)
        head = artifact["sharpEpisodeOutcomeHead"]
        research = output["interpretability"]["sharpEpisodeResearch"]
        self.assertEqual(research["status"], "active_episode")
        self.assertIsNotNone(research["outcomeProbabilities"])
        self.assertAlmostEqual(
            sum(research["outcomeProbabilities"].values()), 1.0
        )
        self.assertEqual(
            research["classificationValueProven"],
            head["classificationValueProven"],
        )
        self.assertEqual(research["proofContract"], head["proofContract"])
        self.assertFalse(research["classificationValueProven"])
        self.assertTrue(research["unprovenResearchProbability"])
        self.assertFalse(research["promotionAuthority"])
        self.assertFalse(output["interpretability"]["promotionAuthority"])

    def test_semantically_tampered_sharp_proof_contract_fails_closed(self) -> None:
        request, _ = self._sharp_stable_case()
        source = request["artifacts"][0]
        artifact = deepcopy(source["portableArtifact"])
        artifact["sharpEpisodeOutcomeHead"]["proofContract"][
            "minimumSamplesPerEvaluationPartition"
        ] = 1
        core = {
            key: value for key, value in artifact.items()
            if key not in {"artifactChecksum", "modelChecksum", "modelVersion"}
        }
        checksum = portable_checksum(core)
        version = f"candlestick-tiny-vit-v2-{checksum[:16]}"
        payload = {**core, "modelChecksum": checksum, "modelVersion": version}
        source["modelVersion"] = version
        source["portableArtifact"] = {
            **payload, "artifactChecksum": _canonical_hash(payload)
        }
        result = run_stable_specialist_inference(request)
        output = result["outputs"][0]
        self.assertEqual(output["status"], "blocked")
        self.assertIn(
            "VISION_PORTABLE_ARTIFACT_CONTRACT_MISMATCH",
            output["readiness"]["blockers"],
        )
        self.assertFalse(output["executionAllowed"])

    def test_v2_artifact_runs_without_torch_in_stable_current_inference(self) -> None:
        legacy_weights = {
            key: value for key, value in self.weights.items()
            if not key.startswith("sharp_head_")
        }
        core = {
            "contractVersion": VISION_V2_ARTIFACT_CONTRACT,
            "algorithm": "candlestick_vision",
            "symbol": "EURUSD",
            "contextLength": 64,
            "horizon": 5,
            "sampleStride": 2,
            "architecture": "causal_trainable_tiny_vit_raw_ohlcv_residual_v2",
            "weights": legacy_weights,
            "classExpectedReturns": [-.0004, 0.0, .0006],
            "supervisionContractVersion": "vision-unified-supervision-v1",
            "supervisionChecksum": "a" * 64,
        }
        checksum = portable_checksum(core)
        version = f"candlestick-tiny-vit-v2-{checksum[:16]}"
        payload = {**core, "modelChecksum": checksum, "modelVersion": version}
        artifact = {**payload, "artifactChecksum": _canonical_hash(payload)}
        start = datetime(2026, 1, 5, tzinfo=timezone.utc)
        clocks = [(start + timedelta(minutes=index)).isoformat().replace("+00:00", "Z") for index in range(100)]
        opens = np.linspace(1.10, 1.11, 100)
        closes = opens + np.sin(np.arange(100) / 7) * .0001
        latest = start + timedelta(minutes=100)
        source = {
            "algorithm": "candlestick_vision", "symbol": "EURUSD",
            "modelVersion": version, "modelType": "candlestick_tiny_vit_5m",
            "architecture": core["architecture"],
            "inputContract": {"pointInTimeSafe": True, "version": VISION_V2_INPUT_CONTRACT},
            "artifactLineage": {}, "portableArtifact": artifact,
        }
        contract = {
            "symbol": "EURUSD", "timeframe": "M1",
            "timestamp": latest.isoformat().replace("+00:00", "Z"),
            "horizonMinutes": 5,
            "labelContractVersion": "cost_adjusted_first_passage_next_open_min_2R_net_1R_net_v3",
            "feedbackContractVersion": "cost_adjusted_first_passage_feedback_v1",
            "fillPolicy": "next_m1_open_after_decision_v1",
            "costModelVersion": "spread_plus_max_25pct_spread_3pct_risk_v1",
            "transactionCost": .00005, "riskDistance": .001,
            "targetDistance": .0022, "minimumRiskReward": 2,
        }
        result = run_stable_specialist_inference({
            "operation": "specialist_stable_inference_bundle",
            "now": (latest + timedelta(seconds=10)).isoformat().replace("+00:00", "Z"),
            "maxStateAgeSeconds": 180,
            "assets": [{
                "symbol": "EURUSD", "timestamps": clocks,
                "opens": opens.tolist(), "closes": closes.tolist(),
                "highs": (np.maximum(opens, closes) + .0002).tolist(),
                "lows": (np.minimum(opens, closes) - .0002).tolist(),
                "tickVolumes": (100 + np.arange(100) % 20).tolist(),
            }],
            "decisionContracts": {"EURUSD": contract},
            "artifacts": [source],
        })
        output = result["outputs"][0]
        self.assertEqual(output["status"], "predicted", output)
        self.assertEqual(output["modelVersion"], version)
        self.assertEqual(output["interpretability"]["contractVersion"], "candlestick-vision-explanation-v1")
        self.assertFalse(output["executionAllowed"])


if __name__ == "__main__":
    unittest.main()
