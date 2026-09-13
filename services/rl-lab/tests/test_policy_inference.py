import sys
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

from app.policy_inference import (
    LoadedPolicy,
    _eligible_policy_statuses,
    _policy_has_current_locked_evidence,
    compose_observation,
    predict_policy,
)
from app.temporal_split import TEMPORAL_SPLIT_CONTRACT_VERSION
from app.training_schemas import RlPredictRequest


class _FakeObservationSpace:
    shape = (8,)


class _FakeModel:
    observation_space = _FakeObservationSpace()

    def __init__(self) -> None:
        self.deterministic: bool | None = None

    def predict(self, _observation: np.ndarray, deterministic: bool = True):
        self.deterministic = deterministic
        return np.asarray([1]), None


class PolicyInferenceTests(unittest.TestCase):
    def test_legacy_artifact_contract_fails_closed(self) -> None:
        legacy = {
            "status": "evaluated",
            "trainingConfig": {"featureCount": 232},
            "qualityGate": {"passed": True},
        }
        self.assertFalse(_policy_has_current_locked_evidence(legacy))
        current = {
            "status": "evaluated",
            "trainingConfig": {
                "temporalSplitContractVersion": (
                    TEMPORAL_SPLIT_CONTRACT_VERSION
                ),
                "evaluationContract": {
                    "contractVersion": TEMPORAL_SPLIT_CONTRACT_VERSION,
                    "sourceWindowDisjoint": True,
                    "selectionPolicy": "train-and-selection-validation-only",
                    "finalEvaluationPolicy": (
                        "frozen-policy-on-locked-holdout-once"
                    ),
                    "stressPolicy": (
                        "locked-holdout-with-multiplied-friction-only"
                    ),
                },
            },
            "qualityGate": {"passed": True},
        }
        self.assertTrue(_policy_has_current_locked_evidence(current))
        current["qualityGate"]["passed"] = False
        self.assertFalse(_policy_has_current_locked_evidence(current))

    def test_rejected_policy_shadow_inference_is_independent_from_broker_demo(self) -> None:
        settings = type(
            "Settings",
            (),
            {
                "rl_shadow_allow_rejected_inference": True,
                "rl_demo_allow_rejected_exploration": False,
            },
        )()
        self.assertEqual(
            _eligible_policy_statuses(True, settings),
            ["evaluated", "approved_for_research", "rejected"],
        )
        self.assertEqual(
            _eligible_policy_statuses(False, settings),
            ["evaluated", "approved_for_research"],
        )

    def test_observation_appends_exact_portfolio_state(self) -> None:
        request = RlPredictRequest(
            features=[1.0, 2.0],
            position=-1.0,
            unrealized_return=0.1,
            equity_return=-0.2,
            drawdown=0.3,
            episode_progress=0.4,
            friction=0.005,
            position_size=0.6,
        )
        observation = compose_observation(request)
        self.assertEqual(observation.shape, (9,))
        self.assertEqual(observation.tolist()[:2], [1.0, 2.0])
        self.assertAlmostEqual(float(observation[-2]), 0.005)

    def test_exploration_defaults_to_disabled(self) -> None:
        request = RlPredictRequest(features=[1.0])
        self.assertFalse(request.exploration)

    def test_demo_exploration_samples_policy_distribution(self) -> None:
        model = _FakeModel()
        policy = LoadedPolicy(
            version="test-policy",
            algorithm="ppo",
            status="rejected",
            feature_count=1,
            model=model,
        )
        request = RlPredictRequest(features=[1.0], exploration=True)
        with (
            patch("app.policy_inference._load_policy", return_value=policy),
            patch(
                "app.policy_inference._action_probabilities",
                return_value=np.asarray([0.1, 0.4, 0.2, 0.2, 0.1]),
            ),
        ):
            result = predict_policy(request, object())
        self.assertFalse(model.deterministic)
        self.assertEqual(result.action_name, "target_long")

    def test_evaluated_policy_inference_remains_deterministic(self) -> None:
        model = _FakeModel()
        policy = LoadedPolicy(
            version="test-policy",
            algorithm="ppo",
            status="evaluated",
            feature_count=1,
            model=model,
        )
        request = RlPredictRequest(features=[1.0])
        with (
            patch("app.policy_inference._load_policy", return_value=policy),
            patch(
                "app.policy_inference._action_probabilities",
                return_value=np.asarray([0.1, 0.4, 0.2, 0.2, 0.1]),
            ),
        ):
            predict_policy(request, object())
        self.assertTrue(model.deterministic)


if __name__ == "__main__":
    unittest.main()
