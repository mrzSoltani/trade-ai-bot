from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.pipeline import Pipeline


class RobustSoftVotingClassifier(ClassifierMixin, BaseEstimator):
    """Soft voter that aligns class columns across heterogeneous estimators.

    This avoids relying on third-party sklearn tag implementations while keeping
    the saved artifact a normal, inspectable sklearn-compatible classifier.
    Keep this class mirrored in model-inference/app/artifact_types.py so joblib
    can safely restore artifacts inside either service.
    """

    def __init__(
        self,
        estimators: list[tuple[str, Any]],
        weights: list[float] | None = None,
    ) -> None:
        self.estimators = estimators
        self.weights = weights

    def fit(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ):
        self.classes_ = np.unique(labels)
        self.estimators_ = []
        for name, estimator in self.estimators:
            fitted = clone(estimator)
            if isinstance(fitted, Pipeline):
                if sample_weight is None:
                    fitted.fit(features, labels)
                else:
                    fitted.fit(
                        features,
                        labels,
                        classifier__sample_weight=sample_weight,
                    )
            else:
                if sample_weight is None:
                    fitted.fit(features, labels)
                else:
                    fitted.fit(
                        features,
                        labels,
                        sample_weight=sample_weight,
                    )
            self.estimators_.append((name, fitted))
        if not self.estimators_:
            raise ValueError("ENSEMBLE_REQUIRES_ESTIMATORS")
        return self

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        total = np.zeros((len(features), len(self.classes_)), dtype=np.float64)
        weights = self.weights or [1.0] * len(self.estimators_)
        if len(weights) != len(self.estimators_):
            raise ValueError("ENSEMBLE_WEIGHT_COUNT_MISMATCH")
        for weight, (_, estimator) in zip(weights, self.estimators_, strict=True):
            probabilities = np.asarray(estimator.predict_proba(features), dtype=np.float64)
            for source_index, label in enumerate(estimator.classes_):
                destination = int(np.flatnonzero(self.classes_ == label)[0])
                total[:, destination] += weight * probabilities[:, source_index]
        return total / float(sum(weights))

    def predict(self, features: np.ndarray) -> np.ndarray:
        indices = np.argmax(self.predict_proba(features), axis=1)
        return self.classes_[indices]


class DirectionalHurdleClassifier(ClassifierMixin, BaseEstimator):
    """Two-stage classifier for a dominant no-trade class.

    Stage A estimates whether an observation is tradeable at all. Stage B is
    fitted only on directional observations and estimates Buy versus Sell.
    Their probabilities are combined into the original three-class contract,
    so downstream evaluation and inference do not need a special case.

    Keep this class mirrored in model-inference/app/artifact_types.py so joblib
    can restore a promoted artifact in the inference service.
    """

    def __init__(
        self,
        activity_estimator: Any,
        direction_estimator: Any,
        flat_class: int = 1,
    ) -> None:
        self.activity_estimator = activity_estimator
        self.direction_estimator = direction_estimator
        self.flat_class = flat_class

    @staticmethod
    def _fit_estimator(
        estimator: Any,
        features: np.ndarray,
        labels: np.ndarray,
        sample_weight: np.ndarray | None,
    ) -> Any:
        if sample_weight is None:
            return estimator.fit(features, labels)
        return estimator.fit(features, labels, sample_weight=sample_weight)

    def fit(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ):
        labels = np.asarray(labels)
        observed_classes = np.unique(labels)
        self.classes_ = np.asarray([0, 1, 2], dtype=observed_classes.dtype)
        if (
            self.flat_class != 1
            or self.flat_class not in observed_classes
            or not set(observed_classes.tolist()).issubset({0, 1, 2})
        ):
            raise ValueError("DIRECTIONAL_HURDLE_REQUIRES_THREE_CLASSES")
        if sample_weight is not None and len(sample_weight) != len(features):
            raise ValueError("SAMPLE_WEIGHT_LENGTH_MISMATCH")

        active_mask = labels != self.flat_class
        if not np.any(active_mask):
            raise ValueError("DIRECTIONAL_HURDLE_REQUIRES_ACTIVE_SAMPLES")
        activity_labels = active_mask.astype(np.int8)
        activity_classes = np.unique(activity_labels)
        self.activity_constant_ = (
            int(activity_classes[0]) if len(activity_classes) == 1 else None
        )
        self.activity_estimator_ = None
        if self.activity_constant_ is None:
            self.activity_estimator_ = clone(self.activity_estimator)
            self._fit_estimator(
                self.activity_estimator_,
                features,
                activity_labels,
                sample_weight,
            )

        directional_labels = labels[active_mask]
        self.direction_classes_ = self.classes_[self.classes_ != self.flat_class]
        observed_directions = np.unique(directional_labels)
        self.direction_constant_ = (
            int(observed_directions[0]) if len(observed_directions) == 1 else None
        )
        self.direction_estimator_ = None
        if self.direction_constant_ is None:
            self.direction_estimator_ = clone(self.direction_estimator)
            directional_weights = (
                sample_weight[active_mask] if sample_weight is not None else None
            )
            self._fit_estimator(
                self.direction_estimator_,
                features[active_mask],
                directional_labels,
                directional_weights,
            )
        return self

    @staticmethod
    def _class_probability(
        estimator: Any,
        probabilities: np.ndarray,
        label: int,
    ) -> np.ndarray:
        matches = np.flatnonzero(np.asarray(estimator.classes_) == label)
        if not len(matches):
            return np.zeros(len(probabilities), dtype=np.float64)
        return probabilities[:, int(matches[0])]

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        sample_count = len(features)
        if self.activity_constant_ is not None:
            probability_active = np.full(
                sample_count,
                float(self.activity_constant_),
                dtype=np.float64,
            )
        else:
            activity_probabilities = np.asarray(
                self.activity_estimator_.predict_proba(features),
                dtype=np.float64,
            )
            probability_active = self._class_probability(
                self.activity_estimator_, activity_probabilities, 1
            )

        conditional = np.zeros(
            (sample_count, len(self.direction_classes_)), dtype=np.float64
        )
        if self.direction_constant_ is not None:
            constant_index = int(
                np.flatnonzero(
                    self.direction_classes_ == self.direction_constant_
                )[0]
            )
            conditional[:, constant_index] = 1.0
        else:
            direction_probabilities = np.asarray(
                self.direction_estimator_.predict_proba(features),
                dtype=np.float64,
            )
            for index, label in enumerate(self.direction_classes_):
                conditional[:, index] = self._class_probability(
                    self.direction_estimator_,
                    direction_probabilities,
                    int(label),
                )

        probability_active = np.clip(probability_active, 0.0, 1.0)
        output = np.zeros((sample_count, len(self.classes_)), dtype=np.float64)
        flat_index = int(np.flatnonzero(self.classes_ == self.flat_class)[0])
        output[:, flat_index] = 1.0 - probability_active
        for direction_index, label in enumerate(self.direction_classes_):
            destination = int(np.flatnonzero(self.classes_ == label)[0])
            output[:, destination] = probability_active * conditional[:, direction_index]
        totals = output.sum(axis=1, keepdims=True)
        return np.divide(
            output,
            totals,
            out=np.zeros_like(output),
            where=totals > 0,
        )

    def predict(self, features: np.ndarray) -> np.ndarray:
        indices = np.argmax(self.predict_proba(features), axis=1)
        return self.classes_[indices]
