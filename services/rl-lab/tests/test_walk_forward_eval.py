import sys
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

from app.evaluation.walk_forward_eval import evaluate_walk_forward_policy


class HoldPolicy:
    def predict(self, observation, deterministic=True):
        return 0, None


class WalkForwardEvidenceTests(unittest.TestCase):
    def test_fold_count_is_not_inflated_by_multiple_episodes(self) -> None:
        length = 300
        continuity = np.ones(length, dtype=bool)
        # Two real temporal episodes inside each of the three requested folds.
        for boundary in (49, 99, 149, 199, 249, 299):
            continuity[boundary] = False
        metrics, records = evaluate_walk_forward_policy(
            HoldPolicy(),
            np.zeros((length, 2), dtype=np.float32),
            np.linspace(1.0, 1.1, length),
            initial_balance=10_000.0,
            max_steps=5_000,
            transaction_costs=np.zeros(length),
            spreads=np.zeros(length),
            position_sizes=np.ones(length),
            next_is_contiguous=continuity,
            folds=3,
            drawdown_limit=0.2,
        )
        self.assertEqual(len(records), 6)
        self.assertEqual(metrics["folds"], 3.0)
        self.assertEqual(metrics["minimum_fold_trades"], 0.0)


if __name__ == "__main__":
    unittest.main()
