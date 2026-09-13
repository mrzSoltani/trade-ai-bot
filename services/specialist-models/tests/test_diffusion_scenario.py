from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone

import numpy as np

from app.diffusion_scenario import _causal_replay_dataset, run_diffusion_baseline


def series(count: int = 720, gap_at: int | None = None) -> tuple[list[str], list[float]]:
    rng = np.random.default_rng(7)
    start = datetime(2026, 1, 5, tzinfo=timezone.utc)
    timestamps: list[str] = []
    closes: list[float] = []
    price = 2_000.0
    for index in range(count):
        offset = index + (10 if gap_at is not None and index >= gap_at else 0)
        timestamps.append((start + timedelta(minutes=offset)).isoformat())
        seasonal = 0.00015 * np.sin(index / 11)
        price *= float(np.exp(seasonal + rng.normal(0, 0.00035)))
        closes.append(price)
    return timestamps, closes


class DiffusionScenarioTests(unittest.TestCase):
    def test_disjoint_history_is_replayed_without_gap_bridging(self) -> None:
        old_timestamps, old_closes = series(420)
        recent_timestamps, recent_closes = series(440)
        recent_timestamps = [
            (datetime.fromisoformat(value) + timedelta(days=60)).isoformat()
            for value in recent_timestamps
        ]
        request = {
            "historicalWindows": [
                {
                    "sourceWindowId": "XAUUSD:old",
                    "timestamps": old_timestamps,
                    "closes": old_closes,
                },
                {
                    "sourceWindowId": "XAUUSD:recent",
                    "timestamps": recent_timestamps,
                    "closes": recent_closes,
                },
            ]
        }
        dataset, window_count, window_ids = _causal_replay_dataset(request, 64, 5)
        self.assertIsNotNone(dataset)
        assert dataset is not None
        self.assertEqual(window_count, 2)
        self.assertEqual(window_ids, ["XAUUSD:old", "XAUUSD:recent"])
        self.assertTrue(np.all(np.diff(dataset.decision_times) > 0))
        # Combining the windows must retain both independent sample sets, not
        # invent contexts or targets across the sixty-day gap.
        old_dataset, _, _ = _causal_replay_dataset(
            {"timestamps": old_timestamps, "closes": old_closes}, 64, 5
        )
        recent_dataset, _, _ = _causal_replay_dataset(
            {"timestamps": recent_timestamps, "closes": recent_closes}, 64, 5
        )
        assert old_dataset is not None and recent_dataset is not None
        self.assertEqual(
            len(dataset.contexts),
            len(old_dataset.contexts) + len(recent_dataset.contexts),
        )
        self.assertEqual(dataset.latest_decision_ms, recent_dataset.latest_decision_ms)

    def test_real_cpu_ddpm_returns_locked_oos_shadow_prediction(self) -> None:
        timestamps, closes = series()
        latest = datetime.fromisoformat(timestamps[-1]) + timedelta(minutes=1)
        result = run_diffusion_baseline(
            {
                "symbol": "XAUUSD",
                "timestamps": timestamps,
                "closes": closes,
                "contextLength": 64,
                "horizon": 5,
                "diffusionSteps": 5,
                "scenarioCount": 40,
                "now": latest.isoformat(),
                "transactionCostReturn": 0.00005,
            }
        )
        self.assertIn(result["status"], {"predicted", "blocked"})
        self.assertTrue(result["researchOnly"])
        self.assertTrue(result["shadowOnly"])
        self.assertFalse(result["executionAllowed"])
        self.assertEqual(result["effectiveDecisionWeight"], 0.0)
        if result["status"] == "predicted":
            self.assertIn(result["prediction"], (-1, 0, 1))
            self.assertEqual(
                result["portableArtifact"]["modelVersion"],
                result["modelVersion"],
            )
            self.assertEqual(len(result["portableArtifact"]["artifactChecksum"]), 64)
        else:
            self.assertIsNone(result["prediction"])
            self.assertIsNone(result["portableArtifact"])
            self.assertIn(
                "DIFFUSION_INCREMENTAL_OOS_VALUE_NOT_PROVEN",
                result["readiness"]["blockers"],
            )
        self.assertAlmostEqual(sum(result["probabilities"].values()), 1.0, places=8)
        self.assertGreaterEqual(result["trainingEvidence"]["lockedOosSamples"], 48)
        self.assertIn("incrementalCrpsVsBootstrap", result["trainingEvidence"]["metrics"])
        self.assertEqual(
            result["inputContract"]["version"],
            "causal-return-ridge-ddpm-dual-timescale-v2",
        )
        self.assertFalse(
            result["inputContract"]["temporalReplay"]["gapBridgingAllowed"]
        )

    def test_stale_latest_state_is_not_emitted_as_prediction(self) -> None:
        timestamps, closes = series()
        result = run_diffusion_baseline(
            {
                "symbol": "EURUSD",
                "timestamps": timestamps,
                "closes": closes,
                "now": "2026-01-08T00:00:00+00:00",
            }
        )
        self.assertEqual(result["status"], "blocked")
        self.assertIsNone(result["prediction"])
        self.assertIn("LATEST_CLOSED_M1_SEQUENCE_STALE", result["readiness"]["blockers"])

    def test_gaps_never_become_synthetic_training_bars(self) -> None:
        timestamps, closes = series(220, gap_at=100)
        result = run_diffusion_baseline(
            {"symbol": "EURUSD", "timestamps": timestamps, "closes": closes}
        )
        self.assertEqual(result["status"], "blocked")
        self.assertIn("CAUSAL_CONTIGUOUS_M1_WINDOWS_BELOW_320", result["readiness"]["blockers"])

    def test_invalid_geometry_fails_closed(self) -> None:
        timestamps, closes = series(100)
        closes[30] = -1
        result = run_diffusion_baseline(
            {"symbol": "EURUSD", "timestamps": timestamps, "closes": closes}
        )
        self.assertEqual(result["status"], "blocked")


if __name__ == "__main__":
    unittest.main()
