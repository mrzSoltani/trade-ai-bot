from __future__ import annotations

from copy import deepcopy
import math
import unittest
from datetime import datetime, timedelta, timezone

import numpy as np

from app.causal_specialists import (
    _Partitions,
    _sharp_context_by_key,
    _sharp_context_validation,
    _sharp_episode_research_evidence,
    _supervision_checksum,
    run_candlestick_vision,
    run_cross_asset_gnn,
)
from app.vision_transformer import (
    SHARP_EPISODE_CHECKSUM_CONTRACT,
    SHARP_EPISODE_CONTEXT_CONTRACT,
    SHARP_EPISODE_DEFINITION,
    sharp_episode_features,
    sharp_episode_outcome,
)


SYMBOLS = ["EURUSD", "GBPUSD", "USDJPY", "XAUUSD", "DJIUSD"]


def _window(window_index: int, bars: int = 800) -> tuple[dict, list[dict]]:
    start = datetime(2026, 1, 5, tzinfo=timezone.utc) + timedelta(days=window_index * 14)
    timestamps = [(start + timedelta(minutes=index)).isoformat().replace("+00:00", "Z") for index in range(bars)]
    assets: list[dict] = []
    target_payload: dict | None = None
    for symbol_index, symbol in enumerate(SYMBOLS):
        price = 100.0 + symbol_index * 20.0
        closes: list[float] = []
        opens: list[float] = []
        highs: list[float] = []
        lows: list[float] = []
        volumes: list[float] = []
        for index in range(bars):
            previous = price
            common = 0.00018 * math.sin((index + window_index * 3) / 11.0)
            relation = 0.00010 * math.cos((index - symbol_index * 2) / 7.0)
            price *= math.exp(common + relation + symbol_index * 0.000002)
            spread = max(previous, price) * 0.00004
            opens.append(previous)
            closes.append(price)
            highs.append(max(previous, price) + spread)
            lows.append(min(previous, price) - spread)
            volumes.append(100.0 + ((index * 13 + symbol_index * 17) % 80))
        assets.append({"symbol": symbol, "timestamps": timestamps, "closes": closes})
        if symbol == "EURUSD":
            target_payload = {
                "sourceWindowId": f"EURUSD:window:{window_index}",
                "timestamps": timestamps,
                "opens": opens,
                "highs": highs,
                "lows": lows,
                "closes": closes,
                "tickVolumes": volumes,
            }
    assert target_payload is not None
    return target_payload, assets


def _sharp_context(windows: list[dict]) -> dict:
    rows: list[dict] = []
    for window in windows:
        opens, highs, lows, closes, volumes = [
            np.asarray(window[field], dtype=np.float64)
            for field in ("opens", "highs", "lows", "closes", "tickVolumes")
        ]
        clocks = window["timestamps"]
        for index in range(63, len(clocks) - 5):
            selected = slice(index - 63, index + 1)
            _, descriptor = sharp_episode_features(
                opens[selected], highs[selected], lows[selected],
                closes[selected], volumes[selected],
            )
            if descriptor is None:
                continue
            future = slice(index + 1, index + 6)
            outcome = sharp_episode_outcome(
                descriptor, float(closes[index]),
                highs[future], lows[future], closes[future],
            )
            event_end = datetime.fromisoformat(clocks[index].replace("Z", "+00:00"))
            decision = event_end + timedelta(minutes=1)
            event_start_index = index - 63 + int(descriptor["eventStartIndex"])
            rows.append({
                "sourceWindowId": window["sourceWindowId"],
                "eventStartTimestamp": clocks[event_start_index],
                "eventEndTimestamp": clocks[index],
                "decisionTimestamp": decision.isoformat().replace("+00:00", "Z"),
                "availableAt": decision.isoformat().replace("+00:00", "Z"),
                "direction": descriptor["direction"],
                "consecutiveBars": descriptor["consecutiveBars"],
                "referenceAtr": descriptor["referenceAtr"],
                "referenceVolumeMedian": descriptor["referenceVolumeMedian"],
                "aggregateBodyAtr": descriptor["aggregateBodyAtr"],
                "aggregateRangeAtr": descriptor["aggregateRangeAtr"],
                "aggregateVolumeRatio": descriptor["aggregateVolumeRatio"],
                "displacementAtr": descriptor["displacementAtr"],
                "efficiency": descriptor["efficiency"],
                "breakoutPrior20": descriptor["breakoutPrior20"],
                "preTrendAtr": descriptor["preTrendAtr"],
                "preCompressionRatio": descriptor["preCompressionRatio"],
                "outcomeMaturityAt": (
                    decision + timedelta(minutes=5)
                ).isoformat().replace("+00:00", "Z"),
                **outcome,
            })
    context = {
        "contractVersion": SHARP_EPISODE_CONTEXT_CONTRACT,
        "contextChecksumContractVersion": SHARP_EPISODE_CHECKSUM_CONTRACT,
        "definitionVersion": SHARP_EPISODE_DEFINITION,
        "symbol": "EURUSD",
        "timeframe": "M1",
        "pointInTimeSafe": True,
        "maturedRowsOnly": True,
        "researchOnly": True,
        "executionAuthority": False,
        "rows": rows,
    }
    context["contextChecksum"] = _supervision_checksum(context)
    return context


class CausalSpecialistTests(unittest.TestCase):
    def test_supervision_checksum_matches_typescript_float64_contract(self) -> None:
        self.assertEqual(
            _supervision_checksum({"z": -0.0, "a": [1, 0.0000001, True, "x"]}),
            "c5a10251714b316093c5e790c5e97d06985e39957f4e3aec7a36c560200ce1d1",
        )

    @classmethod
    def setUpClass(cls) -> None:
        windows = [_window(index) for index in range(4)]
        cls.vision_windows = [window for window, _ in windows]
        cls.graph_windows = [
            {"sourceWindowId": f"cross-assets:window:{index}", "assets": assets}
            for index, (_, assets) in enumerate(windows)
        ]
        last_timestamp = cls.vision_windows[-1]["timestamps"][-1]
        cls.now = (
            datetime.fromisoformat(last_timestamp.replace("Z", "+00:00"))
            + timedelta(minutes=1)
        ).isoformat().replace("+00:00", "Z")
        rows = []
        for window in cls.vision_windows:
            clocks = window["timestamps"]
            closes = window["closes"]
            for index in range(63, len(clocks) - 5):
                decision = datetime.fromisoformat(clocks[index].replace("Z", "+00:00")) + timedelta(minutes=1)
                move = math.log(closes[index + 5] / closes[index])
                label = 1 if move > 0.00001 else -1 if move < -0.00001 else 0
                rows.append({
                    "sourceWindowId": window["sourceWindowId"],
                    "unifiedSourceWindowId": f"unified:{window['sourceWindowId']}",
                    "decisionTimestamp": decision.isoformat().replace("+00:00", "Z"),
                    "labelMaturityAt": (decision + timedelta(minutes=5)).isoformat().replace("+00:00", "Z"),
                    "labelDirection": label,
                    "longReturn": move,
                    "shortReturn": -move,
                    "transactionCost": 0.00001,
                    "riskDistance": closes[index] * 0.0002,
                    "targetDistance": closes[index] * 0.00045,
                    "minimumRiskReward": 2,
                })
        supervision = {
            "contractVersion": "vision-unified-supervision-v1",
            "supervisionChecksumContractVersion": "vision-supervision-sha256-f64be-v1",
            "trainingScopeContract": "single-symbol-supervised-v1",
            "trainingSymbol": "EURUSD",
            "stateVersion": "unified-market-v7",
            "featureSetVersion": "unified-market-v7",
            "featureCount": 242,
            "datasetVersion": "test-v7",
            "manifestId": "test-manifest",
            "labelContractVersion": "cost_adjusted_first_passage_next_open_min_2R_net_1R_net_v3",
            "fillPolicy": "next_m1_open_after_decision_v1",
            "costModelVersion": "spread_plus_max_25pct_spread_3pct_risk_v1",
            "horizonMinutes": 5,
            "maturedRowsOnly": True,
            "maturityPolicy": "decision_timestamp_plus_full_horizon_v1",
            "sourceWindowContract": "specialist_ohlcv_window_joined_to_unified_label_by_exact_decision_timestamp_v1",
            "rows": rows,
        }
        supervision["supervisionChecksum"] = _supervision_checksum(supervision)
        cls.vision_supervision = supervision
        cls.vision_sharp_context = _sharp_context(cls.vision_windows)

    def test_cross_asset_gnn_is_causal_oos_and_shadow_only(self) -> None:
        result = run_cross_asset_gnn({
            "operation": "cross_asset_gnn_train_predict",
            "symbol": "EURUSD",
            "historicalWindows": self.graph_windows,
            "contextLength": 32,
            "horizon": 5,
            "transactionCostReturn": 0.00001,
            "maxStateAgeSeconds": 180,
            "now": self.now,
            "seed": 42,
        })
        self.assertIn(result["status"], {"predicted", "blocked"})
        self.assertTrue(result["researchOnly"])
        self.assertTrue(result["shadowOnly"])
        self.assertFalse(result["executionAllowed"])
        self.assertEqual(result["effectiveDecisionWeight"], 0.0)
        self.assertGreater(result["trainingEvidence"]["samples"], 2_500)
        self.assertTrue(result["trainingEvidence"]["trainOnlyAdjacency"])
        self.assertFalse(result["inputContract"]["crossWindowBridgeAllowed"])
        self.assertTrue(result["inputContract"]["pointInTimeSafe"])
        for field in ("sourceChecksum", "lineageChecksum", "modelChecksum"):
            self.assertEqual(len(result["artifactLineage"][field]), 64)

    def test_candlestick_vision_materializes_past_only_images_and_locked_oos(self) -> None:
        result = run_candlestick_vision({
            "operation": "candlestick_vision_train_predict",
            "symbol": "EURUSD",
            "historicalWindows": self.vision_windows,
            "contextLength": 64,
            "horizon": 5,
            "sampleStride": 1,
            "epochs": 8,
            "supervision": self.vision_supervision,
            "sharpMoveContext": self.vision_sharp_context,
            "transactionCostReturn": 0.00001,
            "maxStateAgeSeconds": 180,
            "now": self.now,
            "seed": 42,
        })
        self.assertIn(result["status"], {"predicted", "blocked"})
        self.assertFalse(result["executionAllowed"])
        self.assertEqual(result["inputContract"]["rasterShape"], [3, 32, 64])
        self.assertEqual(result["inputContract"]["patchShape"], [8, 8])
        self.assertIn("trainable_tiny_vit", result["architecture"])
        self.assertTrue(result["trainingEvidence"]["trainablePatchProjection"])
        self.assertTrue(result["trainingEvidence"]["trainableSelfAttention"])
        self.assertEqual(
            result["trainingEvidence"]["supervision"],
            "exact_cost_adjusted_first_passage_next_open",
        )
        self.assertIn("namedPatterns", result["interpretability"])
        self.assertFalse(result["inputContract"]["crossWindowBridgeAllowed"])
        self.assertTrue(result["trainingEvidence"]["imageRepresentationMaterializedPerSample"])
        self.assertGreater(result["trainingEvidence"]["samples"], 2_500)
        self.assertTrue(result["trainingEvidence"]["sharpEpisodeContextSupplied"])
        self.assertEqual(
            result["trainingEvidence"]["sharpEpisodeContextRows"],
            len(self.vision_sharp_context["rows"]),
        )
        self.assertEqual(
            result["trainingEvidence"]["sharpEpisodeJoinedSamples"],
            len(self.vision_sharp_context["rows"]),
        )
        validation = result["trainingEvidence"]["sharpEpisodeContextValidation"]
        self.assertEqual(
            validation["contractVersion"],
            "vision-sharp-context-row-validation-v1",
        )
        self.assertTrue(validation["contextChecksumVerified"])
        self.assertEqual(validation["acceptedRows"], len(self.vision_sharp_context["rows"]))
        self.assertEqual(validation["quarantinedRows"], 0)
        self.assertFalse(validation["rowCoercionAllowed"])
        self.assertFalse(validation["executionAuthority"])
        sharp_fit = result["trainingEvidence"]["fit"]["sharpEpisodeHead"]
        self.assertEqual(sharp_fit["trainSamples"], 48)
        self.assertFalse(sharp_fit["trained"])
        self.assertEqual(
            sum(value > 0 for value in sharp_fit["trainClassCounts"].values()),
            1,
        )
        self.assertFalse(
            result["trainingEvidence"]["sharpEpisodeResearch"]["executionAuthority"]
        )
        sharp_interpretability = result["interpretability"]["sharpEpisodeResearch"]
        self.assertEqual(
            sharp_interpretability["classificationValueProven"],
            result["trainingEvidence"]["sharpEpisodeResearch"][
                "classificationValueProven"
            ],
        )
        self.assertEqual(
            sharp_interpretability["proofContract"],
            result["trainingEvidence"]["sharpEpisodeResearch"]["proofGate"],
        )
        self.assertFalse(sharp_interpretability["promotionAuthority"])
        self.assertFalse(
            result["inputContract"]["split"]["lockedOosFitOrSelectionAllowed"]
        )
        if not result["trainingEvidence"]["incrementalValueProven"]:
            self.assertEqual(result["status"], "blocked")
            self.assertIsNone(result["portableArtifact"])

    def test_sharp_context_checksum_and_exact_key_contract_fail_closed(self) -> None:
        by_key, blockers, checksum = _sharp_context_by_key(
            {"sharpMoveContext": self.vision_sharp_context}, "EURUSD", 5
        )
        self.assertEqual(blockers, [])
        self.assertEqual(checksum, self.vision_sharp_context["contextChecksum"])
        self.assertIsNotNone(by_key)
        assert by_key is not None
        self.assertEqual(len(by_key), len(self.vision_sharp_context["rows"]))
        first = self.vision_sharp_context["rows"][0]
        decision_ms = int(datetime.fromisoformat(
            first["decisionTimestamp"].replace("Z", "+00:00")
        ).timestamp() * 1_000)
        self.assertIn((first["sourceWindowId"], decision_ms), by_key)

        tampered = deepcopy(self.vision_sharp_context)
        tampered["rows"][0]["aggregateBodyAtr"] += 0.01
        rejected, rejected_blockers, _ = _sharp_context_by_key(
            {"sharpMoveContext": tampered}, "EURUSD", 5
        )
        self.assertIsNone(rejected)
        self.assertEqual(
            rejected_blockers,
            ["VISION_SHARP_CONTEXT_CONTRACT_OR_CHECKSUM_INVALID"],
        )

    def test_gap_efficiency_above_one_is_valid_but_still_requires_causal_rederivation(self) -> None:
        context = deepcopy(self.vision_sharp_context)
        context["rows"][0]["efficiency"] = 1.125
        context["contextChecksum"] = _supervision_checksum({
            key: value for key, value in context.items() if key != "contextChecksum"
        })
        by_key, blockers, checksum = _sharp_context_by_key(
            {"sharpMoveContext": context}, "EURUSD", 5
        )
        self.assertEqual(blockers, [])
        self.assertEqual(checksum, context["contextChecksum"])
        self.assertIsNotNone(by_key)
        assert by_key is not None
        self.assertEqual(len(by_key), len(context["rows"]))

    def test_single_malformed_sharp_row_is_quarantined_without_coercion(self) -> None:
        context = deepcopy(self.vision_sharp_context)
        context["rows"][0]["aggregateBodyAtr"] = "2.5"
        context["contextChecksum"] = _supervision_checksum({
            key: value for key, value in context.items() if key != "contextChecksum"
        })
        validated = _sharp_context_validation(
            {"sharpMoveContext": context}, "EURUSD", 5
        )
        self.assertEqual(validated.blockers, [])
        self.assertIsNotNone(validated.by_key)
        assert validated.by_key is not None
        self.assertEqual(len(validated.by_key), len(context["rows"]) - 1)
        self.assertEqual(validated.validation["quarantinedRows"], 1)
        self.assertEqual(
            validated.validation["quarantineReasonCounts"],
            {"NUMERIC_FIELD_INVALID": 1},
        )
        self.assertEqual(len(validated.validation["quarantineSampleKeyHashes"]), 1)
        self.assertEqual(len(validated.validation["quarantineSampleKeyHashes"][0]), 64)
        self.assertFalse(validated.validation["rowCoercionAllowed"])

    def test_systematic_invalid_rows_and_duplicate_identity_fail_closed(self) -> None:
        malformed = deepcopy(self.vision_sharp_context)
        malformed["rows"][0]["aggregateBodyAtr"] = "2.5"
        malformed["rows"][1]["aggregateBodyAtr"] = "2.5"
        malformed["contextChecksum"] = _supervision_checksum({
            key: value for key, value in malformed.items() if key != "contextChecksum"
        })
        rejected = _sharp_context_validation(
            {"sharpMoveContext": malformed}, "EURUSD", 5
        )
        self.assertIsNone(rejected.by_key)
        self.assertEqual(
            rejected.blockers,
            ["VISION_SHARP_CONTEXT_QUARANTINE_LIMIT_EXCEEDED"],
        )

        duplicate = deepcopy(self.vision_sharp_context)
        duplicate["rows"].append(deepcopy(duplicate["rows"][0]))
        duplicate["contextChecksum"] = _supervision_checksum({
            key: value for key, value in duplicate.items() if key != "contextChecksum"
        })
        duplicate_rejected = _sharp_context_validation(
            {"sharpMoveContext": duplicate}, "EURUSD", 5
        )
        self.assertIsNone(duplicate_rejected.by_key)
        self.assertEqual(
            duplicate_rejected.blockers,
            ["VISION_SHARP_CONTEXT_DUPLICATE_IDENTITY"],
        )

    def test_sharp_proof_requires_positive_bootstrap_lift_over_baseline(self) -> None:
        total = 320
        partitions = _Partitions(
            train=np.arange(0, 96),
            validation=np.arange(96, 192),
            locked_oos=np.arange(192, total),
            train_and_validation=np.arange(0, 192),
            lineage={},
        )
        targets = np.arange(total, dtype=np.int64) % 4
        probabilities = np.zeros((total, 4), dtype=np.float64)
        probabilities[np.arange(total), targets] = 1.0
        evidence = _sharp_episode_research_evidence(
            probabilities, targets, partitions, seed=71
        )
        self.assertTrue(evidence["classificationValueProven"])
        for name in ("validation", "lockedOos"):
            partition = evidence[name]
            self.assertEqual(partition["observedClassCount"], 4)
            self.assertEqual(partition["chanceBalancedAccuracy"], 0.25)
            self.assertEqual(partition["requiredBalancedAccuracy"], 0.30)
            self.assertGreater(
                partition["pairedBlockBootstrap90CiLowerLiftOverBaseline"], 0
            )

        three_class_targets = np.arange(total, dtype=np.int64) % 3
        baseline_probabilities = np.zeros((total, 4), dtype=np.float64)
        baseline_probabilities[:, 0] = 1.0
        weak = _sharp_episode_research_evidence(
            baseline_probabilities, three_class_targets, partitions, seed=73
        )
        self.assertFalse(weak["classificationValueProven"])
        self.assertEqual(weak["validation"]["observedClassCount"], 3)
        self.assertGreater(
            weak["validation"]["requiredBalancedAccuracy"], 1.0 / 3.0
        )
        self.assertLessEqual(
            weak["validation"]["pairedBlockBootstrap90CiLowerLiftOverBaseline"],
            0,
        )

    def test_invalid_requests_fail_closed(self) -> None:
        graph = run_cross_asset_gnn({"symbol": "EURUSD", "historicalWindows": []})
        vision = run_candlestick_vision({"symbol": "EURUSD", "historicalWindows": []})
        self.assertEqual(graph["status"], "blocked")
        self.assertEqual(vision["status"], "blocked")
        self.assertFalse(graph["executionAllowed"])
        self.assertFalse(vision["executionAllowed"])


if __name__ == "__main__":
    unittest.main()
