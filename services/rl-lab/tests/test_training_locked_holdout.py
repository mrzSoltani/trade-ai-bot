import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

from app.config import Settings
from app.temporal_split import TEMPORAL_SPLIT_CONTRACT_VERSION
from app.training import train_research_policy
from app.training_schemas import RlTrainRequest


def request() -> RlTrainRequest:
    rows_per_window = 100
    windows = 12
    length = rows_per_window * windows
    cursor = datetime(2025, 1, 1, tzinfo=timezone.utc)
    timestamps: list[str] = []
    episodes: list[str] = []
    continuity: list[bool] = []
    for window in range(windows):
        for row in range(rows_per_window):
            timestamps.append((cursor + timedelta(minutes=row)).isoformat())
            episodes.append(f"EURUSD:history-window:{window}:segment:0")
            continuity.append(row < rows_per_window - 1)
        cursor += timedelta(minutes=rows_per_window + 30)
    return RlTrainRequest(
        run_id="locked-holdout-regression",
        symbol="EURUSD",
        timeframe="M1",
        features=[[float(index), 1.0] for index in range(length)],
        feature_names=["row", "constant"],
        prices=[1.0 + (index * 0.00001) for index in range(length)],
        transaction_costs=[0.0001 for _ in range(length)],
        timestamps=timestamps,
        episode_ids=episodes,
        next_is_contiguous=continuity,
        temporal_episode_contract_version=(
            "source-window-and-exact-m1-contiguity-v1"
        ),
        policy_contract_version="unified-rl-entry-policy-v1",
        state_version="unified-market-v6",
        label_contract_version="cost-aware-next-open-v3",
        cost_model_version="spread-plus-slippage-v1",
        action_contract_version="target-position-5-v1",
        reward_contract_version="net-return-dd-turnover-v1",
        feature_set_hash="f" * 64,
        dataset_lineage="locked-holdout-dataset",
        train_steps=1_000,
        validation_split=0.2,
        walk_forward_folds=3,
    )


def episode_record() -> dict[str, float]:
    return {
        "total_reward": 1.0,
        "initial_balance": 10_000.0,
        "final_balance": 10_100.0,
        "total_return": 0.01,
        "max_drawdown": 0.01,
        "turnover": 1.0,
        "number_of_trades": 40.0,
        "win_rate": 0.6,
        "exposure": 0.3,
        "transaction_cost": 0.001,
        "spread_cost": 0.0,
        "total_execution_cost": 0.001,
        "return_volatility": 0.01,
        "sharpe": 1.0,
        "steps": 100.0,
        "start_index": 0.0,
        "end_index": 99.0,
    }


class FakePolicy:
    def __init__(self) -> None:
        self.training_modes: list[bool] = []

    def set_training_mode(self, value: bool) -> None:
        self.training_modes.append(value)


class FakeAgent:
    def __init__(self) -> None:
        self.policy = FakePolicy()
        self.learn_calls: list[int] = []

    def learn(self, *, total_timesteps: int, progress_bar: bool) -> None:
        self.learn_calls.append(total_timesteps)

    def save(self, path: str) -> None:
        # Stable-Baselines writes a .zip. The metadata contract is the subject
        # of this regression test, so a small stand-in artifact is sufficient.
        Path(path).with_suffix(".zip").write_bytes(b"fake-policy")


class FakeEnvironment:
    calls: list[dict[str, np.ndarray | int | bool]] = []

    def __init__(self, features, prices, **kwargs) -> None:
        self.features = np.asarray(features)
        self.prices = np.asarray(prices)
        self.max_steps = int(kwargs["max_steps"])
        self.episode_segments = [(0, len(self.prices) - 1)]
        self.calls.append({
            "features": self.features.copy(),
            "prices": self.prices.copy(),
            "transaction_costs": np.asarray(
                kwargs["transaction_costs"]
            ).copy(),
            "continuity": np.asarray(kwargs["next_is_contiguous"]).copy(),
            "random_start": bool(kwargs["random_start"]),
        })


class FakeLogger:
    def __init__(self, settings) -> None:
        pass

    def save_episode(self, document) -> bool:
        return True

    def save_policy(self, document) -> bool:
        return True

    def close(self) -> None:
        pass


class LockedHoldoutTrainingTests(unittest.TestCase):
    def test_fit_selection_and_final_locked_evidence_are_isolated(self) -> None:
        FakeEnvironment.calls = []
        agent = FakeAgent()
        walk_metrics = {
            "mean_return": 0.01,
            "mean_sharpe": 1.0,
            "max_drawdown": 0.01,
            "folds": 3.0,
            "number_of_trades": 75.0,
            "minimum_fold_trades": 20.0,
            "mean_exposure": 0.3,
            "median_return": 0.01,
            "worst_return": 0.005,
        }
        with TemporaryDirectory() as temporary, patch(
            "app.training.configure_torch_runtime"
        ), patch(
            "app.training.ForexTradingEnv",
            FakeEnvironment,
        ), patch(
            "app.training.create_ppo_agent",
            return_value=agent,
        ), patch(
            "app.training.run_policy_contiguous_episodes",
            side_effect=lambda *args, **kwargs: [episode_record()],
        ), patch(
            "app.training.evaluate_walk_forward_policy",
            return_value=(walk_metrics, [episode_record()]),
        ), patch(
            "app.training.MongoRlLogger",
            FakeLogger,
        ):
            result = train_research_policy(
                request(),
                Settings(_env_file=None, rl_artifacts_dir=temporary),
            )

            self.assertEqual(result.status, "evaluated")
            self.assertEqual(agent.learn_calls, [1_000])
            self.assertEqual(agent.policy.training_modes, [False])
            self.assertEqual(len(FakeEnvironment.calls), 4)
            train, selection, locked, locked_stress = FakeEnvironment.calls
            self.assertFalse(np.array_equal(train["features"], selection["features"]))
            self.assertFalse(np.array_equal(selection["features"], locked["features"]))
            np.testing.assert_array_equal(
                locked["features"],
                locked_stress["features"],
            )
            np.testing.assert_allclose(
                locked_stress["transaction_costs"],
                np.asarray(locked["transaction_costs"]) * 1.5,
            )
            self.assertEqual(result.metrics["temporal_split_contract_valid"], 1.0)
            self.assertEqual(result.metrics["locked_holdout_evaluated"], 1.0)
            self.assertNotIn("validation_total_return", result.metrics)
            self.assertNotIn("stress_cost_total_return", result.metrics)

            metadata_path = Path(result.artifact_path or "").with_suffix(
                ".metadata.json"
            )
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            self.assertEqual(
                metadata["temporalSplitContractVersion"],
                TEMPORAL_SPLIT_CONTRACT_VERSION,
            )
            evaluation = metadata["evaluationContract"]
            self.assertEqual(
                evaluation["contractVersion"],
                TEMPORAL_SPLIT_CONTRACT_VERSION,
            )
            self.assertTrue(evaluation["sourceWindowDisjoint"])
            self.assertEqual(
                evaluation["stressPolicy"],
                "locked-holdout-with-multiplied-friction-only",
            )
            train_windows = set(evaluation["train"]["sourceWindows"])
            selection_windows = set(
                evaluation["selectionValidation"]["sourceWindows"]
            )
            locked_windows = set(evaluation["lockedHoldout"]["sourceWindows"])
            self.assertFalse(train_windows & selection_windows)
            self.assertFalse(train_windows & locked_windows)
            self.assertFalse(selection_windows & locked_windows)

    def test_legacy_request_without_temporal_contract_rejects_before_fit(self) -> None:
        legacy = RlTrainRequest(
            run_id="legacy-no-locked-evidence",
            symbol="EURUSD",
            timeframe="M15",
            features=[[0.0] for _ in range(500)],
            prices=[1.0 for _ in range(500)],
            train_steps=1_000,
        )
        with patch("app.training.configure_torch_runtime"), patch(
            "app.training.create_ppo_agent"
        ) as create_agent:
            result = train_research_policy(legacy, Settings(_env_file=None))
        self.assertEqual(result.status, "rejected")
        self.assertEqual(result.metrics["temporal_split_contract_valid"], 0.0)
        self.assertIn("TEMPORAL_SPLIT_METADATA_MISSING", result.rejection_reasons)
        create_agent.assert_not_called()


if __name__ == "__main__":
    unittest.main()
