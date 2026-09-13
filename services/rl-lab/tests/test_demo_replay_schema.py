import sys
from pathlib import Path
import unittest
from datetime import datetime, timedelta, timezone

from pydantic import ValidationError

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

from app.training_schemas import RlTrainRequest
from app.agents.ppo_agent import create_ppo_agent
from app.envs.forex_trading_env import ForexTradingEnv
from app.training import _pretrain_from_demo


def base_request(**overrides):
    values = {
        "run_id": "test-demo-replay",
        "symbol": "EURUSD",
        "timeframe": "M15",
        "features": [[0.0, 1.0] for _ in range(500)],
        "prices": [1.1 + (index * 0.00001) for index in range(500)],
        "feature_names": ["a", "b"],
    }
    values.update(overrides)
    return RlTrainRequest(**values)


def temporal_contract():
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    return {
        "timestamps": [
            (start + timedelta(minutes=index)).isoformat()
            for index in range(500)
        ],
        "temporal_episode_contract_version": (
            "source-window-and-exact-m1-contiguity-v1"
        ),
        "episode_ids": ["EURUSD:window:0" for _ in range(500)],
        "next_is_contiguous": [True for _ in range(499)] + [False],
    }


class DemoReplaySchemaTests(unittest.TestCase):
    def test_unified_policy_requires_and_accepts_exact_contract_metadata(self) -> None:
        request = base_request(
            **temporal_contract(),
            timeframe="M1",
            policy_contract_version="unified-rl-entry-policy-v1",
            state_version="unified-market-v6",
            label_contract_version="cost-aware-next-open-v3",
            cost_model_version="spread-plus-slippage-v1",
            action_contract_version="target-position-5-v1",
            reward_contract_version="net-return-dd-turnover-v1",
            feature_set_hash="a" * 64,
            dataset_lineage="dataset-sha256",
        )
        self.assertEqual(
            request.policy_contract_version,
            "unified-rl-entry-policy-v1",
        )
        self.assertEqual(request.timeframe, "M1")

    def test_unified_policy_rejects_legacy_timeframe_and_incomplete_contract(self) -> None:
        with self.assertRaisesRegex(
            ValidationError, "UNIFIED_RL_TIMEFRAME_MUST_BE_M1"
        ):
            base_request(policy_contract_version="unified-rl-entry-policy-v1")
        with self.assertRaisesRegex(
            ValidationError, "UNIFIED_RL_CONTRACT_METADATA_MISSING"
        ):
            base_request(
                timeframe="M1",
                policy_contract_version="unified-rl-entry-policy-v1",
            )

    def test_unified_policy_requires_chronological_timestamps(self) -> None:
        contract = temporal_contract()
        contract.pop("timestamps")
        with self.assertRaisesRegex(
            ValidationError,
            "UNIFIED_RL_TIMESTAMPS_MISSING",
        ):
            base_request(
                **contract,
                timeframe="M1",
                policy_contract_version="unified-rl-entry-policy-v1",
                state_version="unified-market-v6",
                label_contract_version="cost-aware-next-open-v3",
                cost_model_version="spread-plus-slippage-v1",
                action_contract_version="target-position-5-v1",
                reward_contract_version="net-return-dd-turnover-v1",
                feature_set_hash="d" * 64,
                dataset_lineage="dataset-sha256",
            )
        contract = temporal_contract()
        contract["timestamps"][250], contract["timestamps"][251] = (
            contract["timestamps"][251],
            contract["timestamps"][250],
        )
        with self.assertRaisesRegex(
            ValidationError,
            "TIMESTAMPS_MUST_BE_CHRONOLOGICAL",
        ):
            base_request(
                **contract,
                timeframe="M1",
                policy_contract_version="unified-rl-entry-policy-v1",
                state_version="unified-market-v6",
                label_contract_version="cost-aware-next-open-v3",
                cost_model_version="spread-plus-slippage-v1",
                action_contract_version="target-position-5-v1",
                reward_contract_version="net-return-dd-turnover-v1",
                feature_set_hash="e" * 64,
                dataset_lineage="dataset-sha256",
            )

    def test_unified_policy_rejects_action_reward_or_feature_hash_mismatch(self) -> None:
        common = {
            **temporal_contract(),
            "timeframe": "M1",
            "policy_contract_version": "unified-rl-entry-policy-v1",
            "state_version": "unified-market-v6",
            "label_contract_version": "cost-aware-next-open-v3",
            "cost_model_version": "spread-plus-slippage-v1",
            "action_contract_version": "target-position-5-v1",
            "reward_contract_version": "net-return-dd-turnover-v1",
            "feature_set_hash": "b" * 64,
            "dataset_lineage": "dataset-sha256",
        }
        with self.assertRaisesRegex(
            ValidationError, "UNIFIED_RL_ACTION_CONTRACT_MISMATCH"
        ):
            base_request(**{**common, "action_contract_version": "legacy-actions"})
        with self.assertRaisesRegex(
            ValidationError, "UNIFIED_RL_REWARD_CONTRACT_MISMATCH"
        ):
            base_request(**{**common, "reward_contract_version": "gross-pnl"})
        with self.assertRaisesRegex(
            ValidationError, "UNIFIED_RL_FEATURE_SET_HASH_INVALID"
        ):
            base_request(**{**common, "feature_set_hash": "not-a-sha256"})

    def test_unified_policy_rejects_a_transition_across_episode_boundaries(self) -> None:
        contract = temporal_contract()
        contract["episode_ids"] = [
            "old" if index < 250 else "recent" for index in range(500)
        ]
        # The boundary at 249 is deliberately marked contiguous and must fail.
        with self.assertRaisesRegex(
            ValidationError, "TEMPORAL_EPISODE_CONTINUITY_MISMATCH"
        ):
            base_request(
                **contract,
                timeframe="M1",
                policy_contract_version="unified-rl-entry-policy-v1",
                state_version="unified-market-v6",
                label_contract_version="cost-aware-next-open-v3",
                cost_model_version="spread-plus-slippage-v1",
                action_contract_version="target-position-5-v1",
                reward_contract_version="net-return-dd-turnover-v1",
                feature_set_hash="c" * 64,
                dataset_lineage="dataset-sha256",
            )

    def test_accepts_complete_bounded_replay(self) -> None:
        request = base_request(
            demo_features=[[0.1, 0.2]],
            demo_actions=[1],
            demo_rewards=[0.001],
            demo_sample_weights=[1.0],
            demo_transaction_costs=[0.0001],
            demo_timestamps=["2024-01-01T00:00:00Z"],
            demo_reward_detail_contract_version=(
                "unified-demo-fast-profit-target-and-explicit-weight-v3"
            ),
        )
        self.assertEqual(request.demo_actions, [1])
        self.assertEqual(
            request.demo_reward_detail_contract_version,
            "unified-demo-fast-profit-target-and-explicit-weight-v3",
        )

    def test_rejects_partial_replay_payload(self) -> None:
        with self.assertRaisesRegex(ValidationError, "DEMO_REPLAY_FIELDS_MUST_BE_SUPPLIED_TOGETHER"):
            base_request(demo_features=[[0.1, 0.2]], demo_actions=[1])

    def test_rejects_feature_shape_and_invalid_action(self) -> None:
        with self.assertRaisesRegex(ValidationError, "DEMO_REPLAY_FEATURE_DIMENSION_MISMATCH"):
            base_request(
                demo_features=[[0.1]],
                demo_actions=[1],
                demo_rewards=[0.001],
                demo_sample_weights=[1.0],
                demo_transaction_costs=[0.0001],
                demo_timestamps=["2024-01-01T00:00:00Z"],
            )
        with self.assertRaisesRegex(ValidationError, "DEMO_REPLAY_ACTION_OUT_OF_RANGE"):
            base_request(
                demo_features=[[0.1, 0.2]],
                demo_actions=[9],
                demo_rewards=[0.001],
                demo_sample_weights=[1.0],
                demo_transaction_costs=[0.0001],
                demo_timestamps=["2024-01-01T00:00:00Z"],
            )

    def test_ppo_demo_warm_start_consumes_mature_labels(self) -> None:
        request = base_request(
            demo_features=[[0.1, 0.2] for _ in range(5)],
            demo_actions=[1, 2, 1, 3, 2],
            demo_rewards=[0.001, -0.001, 0.002, 0.0, 0.0005],
            demo_sample_weights=[1.1, 1.0, 1.2, 0.9, 1.0],
            demo_transaction_costs=[0.0001 for _ in range(5)],
            demo_timestamps=[
                "2024-01-01T00:00:00Z",
                "2024-01-01T00:01:00Z",
                "2024-01-01T00:02:00Z",
                "2024-01-01T00:03:00Z",
                "2024-01-01T00:04:00Z",
            ],
        )
        environment = ForexTradingEnv(
            request.features,
            request.prices,
            max_steps=100,
        )
        samples, loss = _pretrain_from_demo(
            create_ppo_agent(environment, seed=7),
            request,
            cutoff_timestamp="2024-01-02T00:00:00Z",
        )
        self.assertEqual(samples, 5)
        self.assertTrue(loss > 0)

    def test_warm_start_excludes_demo_rows_after_training_cutoff(self) -> None:
        request = base_request(
            demo_features=[[0.1, 0.2] for _ in range(7)],
            demo_actions=[1, 2, 1, 3, 2, 1, 2],
            demo_rewards=[0.001, -0.001, 0.002, 0.0, 0.0005, 0.001, -0.001],
            demo_sample_weights=[1.1, 1.0, 1.2, 0.9, 1.0, 1.1, 1.0],
            demo_transaction_costs=[0.0001 for _ in range(7)],
            demo_timestamps=[
                "2023-12-31T23:55:00Z",
                "2023-12-31T23:56:00Z",
                "2023-12-31T23:57:00Z",
                "2023-12-31T23:58:00Z",
                "2023-12-31T23:59:00Z",
                "2024-01-02T00:02:00Z",
                "2024-01-02T00:03:00Z",
            ],
        )
        environment = ForexTradingEnv(request.features, request.prices, max_steps=100)
        samples, _ = _pretrain_from_demo(
            create_ppo_agent(environment, seed=8),
            request,
            cutoff_timestamp="2024-01-01T00:00:00Z",
        )
        self.assertEqual(samples, 5)


if __name__ == "__main__":
    unittest.main()
