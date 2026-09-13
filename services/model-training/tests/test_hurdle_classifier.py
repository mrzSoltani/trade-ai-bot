from __future__ import annotations

import io
import unittest

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression

from app.artifact_types import DirectionalHurdleClassifier
from app.train import _normalized_feature_importance


def _classifier() -> DirectionalHurdleClassifier:
    return DirectionalHurdleClassifier(
        activity_estimator=LogisticRegression(max_iter=500, class_weight="balanced"),
        direction_estimator=LogisticRegression(max_iter=500, class_weight="balanced"),
        flat_class=1,
    )


class DirectionalHurdleClassifierTests(unittest.TestCase):
    def test_combines_activity_and_direction_into_three_class_probabilities(self):
        features = np.asarray(
            [
                [-3.0, 1.0],
                [-2.0, 0.5],
                [-0.2, 0.0],
                [0.0, 0.1],
                [2.0, 0.5],
                [3.0, 1.0],
            ],
            dtype=np.float64,
        )
        # Encoded [-1, 0, 1] classes: 0=Sell, 1=No-trade, 2=Buy.
        labels = np.asarray([0, 0, 1, 1, 2, 2], dtype=np.int32)
        model = _classifier().fit(features, labels)

        probabilities = model.predict_proba(features)
        self.assertEqual(probabilities.shape, (6, 3))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-9)
        self.assertEqual(list(model.classes_), [0, 1, 2])
        self.assertTrue(set(model.predict(features).tolist()).issubset({0, 1, 2}))

    def test_one_observed_direction_round_trips_without_changing_classes(self):
        features = np.asarray(
            [[-2.0], [-1.0], [0.0], [0.2], [0.4], [0.8]], dtype=np.float64
        )
        labels = np.asarray([0, 0, 1, 1, 1, 1], dtype=np.int32)
        model = _classifier().fit(features, labels)
        buffer = io.BytesIO()
        joblib.dump(model, buffer)
        buffer.seek(0)
        restored = joblib.load(buffer)

        probabilities = restored.predict_proba(features)
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-9)
        # Missing Buy observations are represented explicitly rather than
        # failing an early fold or silently changing the class contract.
        np.testing.assert_allclose(probabilities[:, 2], 0.0, atol=1e-12)

    def test_two_stage_native_importance_is_combined_for_stability_evidence(self):
        features = np.asarray(
            [[-3.0, 1.0], [-2.0, .5], [-.2, 0.0], [0.0, .1], [2.0, .5], [3.0, 1.0]],
            dtype=np.float64,
        )
        labels = np.asarray([0, 0, 1, 1, 2, 2], dtype=np.int32)
        importance = _normalized_feature_importance(
            _classifier().fit(features, labels),
            2,
        )
        self.assertIsNotNone(importance)
        assert importance is not None
        self.assertEqual(len(importance), 2)
        self.assertAlmostEqual(float(np.sum(importance)), 1.0, places=12)
        self.assertTrue(np.all(importance >= 0))


if __name__ == "__main__":
    unittest.main()
