from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import os

from app.config import Settings
from app.offline_rl import (
    _replace_with_retry,
    assess_readiness,
    grpo_readiness,
    predict_offline_cql,
    train_offline_cql,
)
from app.offline_schemas import (
    OfflinePredictRequest,
    OfflineTrainRequest,
    OfflineTransition,
)


def transition(index: int) -> OfflineTransition:
    state_at = datetime(2026, 7, 1, tzinfo=timezone.utc) + timedelta(hours=index)
    closed_at = state_at + timedelta(minutes=5)
    next_at = closed_at + timedelta(minutes=1)
    action = 1 if index % 2 == 0 else 2
    signal = 1.0 if action == 1 else -1.0
    return OfflineTransition(
        transition_id=f"transition-{index:04d}",
        source_signal_id=f"signal-{index:04d}",
        state_timestamp=state_at.isoformat(),
        closed_at=closed_at.isoformat(),
        next_state_timestamp=next_at.isoformat(),
        label_available_at=next_at.isoformat(),
        state=[signal, index / 120.0],
        next_state=[signal * 0.9, (index + 1) / 120.0],
        action=action,
        reward=0.002 if index % 5 else -0.0005,
        behavior_probability=0.45,
        actual_cost_return=0.0001,
        done=True,
    )


def request(count: int = 120, epochs: int = 3) -> OfflineTrainRequest:
    return OfflineTrainRequest(
        run_id="offline-cql-test",
        symbol="XAUUSD",
        transitions=[transition(index) for index in range(count)],
        feature_names=["signal", "clock"],
        state_version="unified-market-v6",
        feature_set_hash="a" * 64,
        dataset_lineage="b" * 64,
        reward_contract_version="unified-demo-fast-profit-target-and-explicit-weight-v3",
        minimum_transitions=60,
        minimum_action_samples=10,
        minimum_independent_days=3,
        epochs=epochs,
        batch_size=32,
        seed=7,
    )


class OfflineRlTests(unittest.TestCase):
    def test_atomic_artifact_publish_retries_transient_windows_lock(self) -> None:
        with TemporaryDirectory() as temporary:
            source = Path(temporary) / "policy.tmp"
            target = Path(temporary) / "policy.pt"
            source.write_text("new", encoding="utf-8")
            target.write_text("old", encoding="utf-8")
            original_replace = os.replace
            attempts = 0

            def transient_replace(left: Path, right: Path) -> None:
                nonlocal attempts
                attempts += 1
                if attempts < 3:
                    raise PermissionError("temporary Windows reader lock")
                original_replace(left, right)

            with patch("app.offline_rl.os.replace", side_effect=transient_replace), patch(
                "app.offline_rl.time.sleep"
            ) as sleep:
                _replace_with_retry(source, target)

            self.assertEqual(attempts, 3)
            self.assertEqual(target.read_text(encoding="utf-8"), "new")
            self.assertFalse(source.exists())
            self.assertEqual(sleep.call_count, 2)

    def test_atomic_artifact_publish_does_not_retry_non_transient_error(self) -> None:
        with TemporaryDirectory() as temporary:
            source = Path(temporary) / "policy.tmp"
            target = Path(temporary) / "policy.pt"
            source.write_text("new", encoding="utf-8")
            target.write_text("old", encoding="utf-8")
            failure = OSError(28, "disk failure")
            with patch("app.offline_rl.os.replace", side_effect=failure) as replace, patch(
                "app.offline_rl.time.sleep"
            ) as sleep, self.assertRaises(OSError):
                _replace_with_retry(source, target)
            self.assertEqual(replace.call_count, 1)
            self.assertEqual(sleep.call_count, 0)
            self.assertEqual(target.read_text(encoding="utf-8"), "old")
            self.assertFalse(source.exists())

    def test_point_in_time_transition_rejects_future_label_leakage(self) -> None:
        value = transition(0).model_dump()
        value["label_available_at"] = value["closed_at"]
        with self.assertRaisesRegex(ValueError, "OFFLINE_RL_POINT_IN_TIME_ORDER_INVALID"):
            OfflineTransition(**value)

    def test_readiness_blocks_incomplete_behavior_support(self) -> None:
        candidate = request(count=40)
        readiness = assess_readiness(candidate)
        self.assertFalse(readiness["ready"])
        self.assertIn(
            "OFFLINE_RL_TRANSITIONS_BELOW_MINIMUM", readiness["reasons"]
        )
        self.assertEqual(readiness["executionAllowed"], False)

    def test_grpo_has_zero_authority_without_real_grouped_counterfactuals(self) -> None:
        readiness = grpo_readiness()
        self.assertFalse(readiness["ready"])
        self.assertEqual(readiness["groupedCounterfactualActionSets"], 0)
        self.assertEqual(readiness["authorityWeight"], 0.0)

    def test_cql_trains_with_locked_ope_and_writes_safe_shadow_artifact(self) -> None:
        with TemporaryDirectory() as temporary:
            settings = Settings(rl_artifacts_dir=temporary)
            result = train_offline_cql(request(), settings)
            self.assertIn(result.status, {"evaluated", "rejected"})
            self.assertTrue(result.policy_version.startswith("offline-cql-XAUUSD-"))
            self.assertIsNotNone(result.artifact_path)
            self.assertGreaterEqual(result.metrics["ope_effective_sample_size"], 0)
            metadata_path = (
                Path(temporary)
                / "offline-cql"
                / f"{result.policy_version}.metadata.json"
            )
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            self.assertTrue(metadata["researchOnly"])
            self.assertTrue(metadata["shadowOnly"])
            self.assertFalse(metadata["executionAllowed"])
            self.assertFalse(metadata["autoDeployAllowed"])
            self.assertEqual(metadata["authorityWeight"], 0.0)
            self.assertEqual(
                metadata["chronologicalSplit"],
                {
                    "train": 72,
                    "validation": 24,
                    "lockedHoldout": 24,
                    "lockedHoldoutFirstTimestamp": transition(96).state_timestamp,
                },
            )

            prediction = predict_offline_cql(
                OfflinePredictRequest(
                    policy_version=result.policy_version,
                    features=[1.0, 1.0],
                    allow_rejected_shadow=result.status == "rejected",
                ),
                settings,
            )
            self.assertEqual(sum(prediction.probabilities.values()), 1.0)
            self.assertFalse(prediction.execution_allowed)
            self.assertTrue(prediction.shadow_only)

            # Integrity is checked on every inference, not just first load.
            artifact = Path(result.artifact_path or "")
            artifact.write_bytes(artifact.read_bytes() + b"tampered")
            with self.assertRaisesRegex(
                ValueError, "OFFLINE_RL_ARTIFACT_INTEGRITY_FAILED"
            ):
                predict_offline_cql(
                    OfflinePredictRequest(
                        policy_version=result.policy_version,
                        features=[1.0, 1.0],
                        allow_rejected_shadow=True,
                    ),
                    settings,
                )


if __name__ == "__main__":
    unittest.main()
