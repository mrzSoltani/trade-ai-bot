import sys
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

from app.envs.forex_trading_env import ForexTradingEnv
from app.storage.mongo_logger import MongoRlLogger


class ForexTradingEnvironmentTests(unittest.TestCase):
    def test_action_only_receives_forward_return(self) -> None:
        environment = ForexTradingEnv(
            np.zeros((4, 2)),
            np.asarray([100.0, 110.0, 121.0, 121.0]),
            transaction_cost=0.0,
            max_steps=3,
        )
        environment.reset()
        _, _, _, _, _ = environment.step(ForexTradingEnv.HOLD)
        self.assertAlmostEqual(environment.balance, 10_000.0)

        _, _, _, _, info = environment.step(ForexTradingEnv.TARGET_LONG)
        self.assertAlmostEqual(environment.entry_price, 110.0)
        self.assertAlmostEqual(environment.balance, 11_000.0)
        self.assertAlmostEqual(info["market_return"], 0.10)

    def test_per_step_commission_and_spread_are_charged_on_turnover(self) -> None:
        environment = ForexTradingEnv(
            np.zeros((3, 1)),
            np.asarray([100.0, 100.0, 100.0]),
            transaction_costs=[0.001, 0.001, 0.001],
            spreads=[0.002, 0.002, 0.002],
            max_steps=2,
        )
        environment.reset()
        _, _, _, _, info = environment.step(ForexTradingEnv.TARGET_LONG)
        self.assertAlmostEqual(info["transaction_cost"], 0.001)
        self.assertAlmostEqual(info["spread_cost"], 0.001)
        self.assertAlmostEqual(environment.balance, 9_980.0)

    def test_position_size_is_target_and_reduce_action_halves_it(self) -> None:
        environment = ForexTradingEnv(
            np.zeros((4, 1)),
            np.asarray([100.0, 100.0, 100.0, 100.0]),
            transaction_cost=0.0,
            position_sizes=[0.8, 0.6, 0.4, 0.2],
            max_steps=3,
        )
        environment.reset()
        environment.step(ForexTradingEnv.TARGET_LONG)
        self.assertAlmostEqual(environment.position, 0.8)
        _, _, _, _, info = environment.step(ForexTradingEnv.REDUCE_HALF)
        self.assertAlmostEqual(environment.position, 0.4)
        self.assertAlmostEqual(info["turnover"], 0.4)

    def test_loss_is_penalized_more_than_equal_gain_is_rewarded(self) -> None:
        gain = ForexTradingEnv(
            np.zeros((3, 1)),
            np.asarray([100.0, 101.0, 101.0]),
            transaction_cost=0.0,
            max_steps=2,
            turnover_penalty=0.0,
        )
        loss = ForexTradingEnv(
            np.zeros((3, 1)),
            np.asarray([100.0, 99.0, 99.0]),
            transaction_cost=0.0,
            max_steps=2,
            turnover_penalty=0.0,
        )
        gain.reset()
        loss.reset()
        _, gain_reward, _, _, gain_info = gain.step(ForexTradingEnv.TARGET_LONG)
        _, loss_reward, _, _, loss_info = loss.step(ForexTradingEnv.TARGET_LONG)

        self.assertAlmostEqual(gain_reward, 1.0)
        self.assertLess(loss_reward, -abs(gain_reward))
        self.assertGreater(loss_info["reward_downside_cost"], 0.0)
        self.assertGreater(loss_info["reward_drawdown_cost"], 0.0)
        self.assertEqual(gain_info["reward_downside_cost"], 0.0)

    def test_reward_penalties_reject_negative_values(self) -> None:
        with self.assertRaisesRegex(ValueError, "REWARD_PENALTIES"):
            ForexTradingEnv(
                np.zeros((3, 1)),
                np.asarray([100.0, 100.0, 100.0]),
                downside_penalty=-0.1,
            )

    def test_random_episode_start_is_seeded_and_bounded(self) -> None:
        environment = ForexTradingEnv(
            np.zeros((20, 1)),
            np.linspace(100.0, 101.0, 20),
            max_steps=5,
            random_start=True,
        )
        _, first = environment.reset(seed=19)
        _, second = environment.reset(seed=19)
        self.assertEqual(
            first["episode_start_index"],
            second["episode_start_index"],
        )
        self.assertGreaterEqual(first["episode_start_index"], 0)
        self.assertLessEqual(first["episode_end_index"], 19)

    def test_disjoint_replay_windows_are_separate_episodes(self) -> None:
        environment = ForexTradingEnv(
            np.zeros((6, 1)),
            np.asarray([100.0, 101.0, 500.0, 505.0, 510.0, 900.0]),
            transaction_cost=0.0,
            max_steps=5,
            next_is_contiguous=[True, False, True, True, False, False],
        )
        self.assertEqual(environment.episode_segments, [(0, 1), (2, 4)])
        _, info = environment.reset(options={"start_index": 0, "max_steps": 5})
        self.assertEqual(info["episode_end_index"], 1)
        _, _, terminated, _, step_info = environment.step(
            ForexTradingEnv.TARGET_LONG
        )
        self.assertTrue(terminated)
        # The synthetic 101 -> 500 boundary is never observed as a return.
        self.assertAlmostEqual(step_info["asset_return"], 0.01)
        with self.assertRaisesRegex(
            ValueError, "START_INDEX_HAS_NO_CONTIGUOUS_TRANSITION"
        ):
            environment.reset(options={"start_index": 1})

    def test_logger_uses_canonical_collection_names(self) -> None:
        self.assertEqual(MongoRlLogger.POLICY_COLLECTION, "rlpolicies")
        self.assertEqual(MongoRlLogger.EPISODE_COLLECTION, "rlepisodes")


if __name__ == "__main__":
    unittest.main()
