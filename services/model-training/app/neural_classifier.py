from __future__ import annotations

from importlib.metadata import version
from threading import RLock
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

from .resource_control import configure_torch_runtime


class TabMClassifier(ClassifierMixin, BaseEstimator):
    """Sklearn-compatible, research-only wrapper around the official TabM.

    TabM is a parameter-efficient ensemble of MLPs.  This wrapper deliberately
    exposes only the flat, numerical feature contract already validated by the
    training service.  It is a challenger/shadow estimator: constructing or
    loading it does not grant trade-execution authority.

    Keep this file byte-for-byte aligned with the sibling service's
    ``app/neural_classifier.py``.  Joblib records the stable module path
    ``app.neural_classifier.TabMClassifier`` in both services.
    """

    research_only = True
    deployment_stage = "challenger_shadow"
    final_trade_decision = False

    def __init__(
        self,
        *,
        epochs: int = 24,
        batch_size: int = 256,
        learning_rate: float = 0.002,
        weight_decay: float = 0.00001,
        ensemble_size: int = 8,
        n_blocks: int = 2,
        d_block: int = 128,
        dropout: float = 0.1,
        class_weight: str | None = "sqrt_balanced",
        device: str = "auto",
        num_threads: int = 2,
        seed: int = 42,
    ) -> None:
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.ensemble_size = ensemble_size
        self.n_blocks = n_blocks
        self.d_block = d_block
        self.dropout = dropout
        self.class_weight = class_weight
        self.device = device
        self.num_threads = num_threads
        self.seed = seed

    @staticmethod
    def _dependencies() -> tuple[Any, Any]:
        try:
            import torch
            from tabm import TabM
        except (ImportError, OSError) as error:
            raise RuntimeError(
                "TABM_DEPENDENCY_UNAVAILABLE: install tabm and torch"
            ) from error
        return torch, TabM

    def _validate_hyperparameters(self) -> None:
        integer_ranges = {
            "epochs": (self.epochs, 1, 500),
            "batch_size": (self.batch_size, 2, 65_536),
            "ensemble_size": (self.ensemble_size, 1, 64),
            "n_blocks": (self.n_blocks, 1, 8),
            "d_block": (self.d_block, 4, 1_024),
            "num_threads": (self.num_threads, 1, 64),
            "seed": (self.seed, 0, 2_147_483_647),
        }
        for name, (value, minimum, maximum) in integer_ranges.items():
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or not minimum <= value <= maximum
            ):
                raise ValueError(f"TABM_{name.upper()}_OUT_OF_RANGE")
        if not 0 < float(self.learning_rate) <= 0.1:
            raise ValueError("TABM_LEARNING_RATE_OUT_OF_RANGE")
        if not 0 <= float(self.weight_decay) <= 0.1:
            raise ValueError("TABM_WEIGHT_DECAY_OUT_OF_RANGE")
        if not 0 <= float(self.dropout) < 1:
            raise ValueError("TABM_DROPOUT_OUT_OF_RANGE")
        if self.class_weight not in (None, "balanced", "sqrt_balanced"):
            raise ValueError("TABM_CLASS_WEIGHT_UNSUPPORTED")
        if self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError("TABM_DEVICE_UNSUPPORTED")

    def _resolve_device(self, torch: Any) -> str:
        if self.device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("TABM_CUDA_REQUESTED_BUT_UNAVAILABLE")
        return self.device

    def _prepare_features(
        self,
        features: np.ndarray | list[list[float]],
        *,
        fitting: bool,
    ) -> np.ndarray:
        values = np.asarray(features, dtype=np.float32)
        if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
            raise ValueError("TABM_FEATURE_MATRIX_MUST_BE_NONEMPTY_2D")
        if not np.isfinite(values).all():
            raise ValueError("TABM_FEATURES_MUST_BE_FINITE")
        if fitting:
            self.n_features_in_ = int(values.shape[1])
            self.feature_mean_ = values.mean(axis=0, dtype=np.float64).astype(
                np.float32
            )
            scale = values.std(axis=0, dtype=np.float64).astype(np.float32)
            self.feature_scale_ = np.where(scale > 1e-7, scale, 1.0).astype(
                np.float32
            )
        else:
            if not hasattr(self, "model_"):
                raise RuntimeError("TABM_ESTIMATOR_NOT_FITTED")
            if values.shape[1] != self.n_features_in_:
                raise ValueError("TABM_FEATURE_COUNT_MISMATCH")
        return np.ascontiguousarray(
            (values - self.feature_mean_) / self.feature_scale_,
            dtype=np.float32,
        )

    def _class_weights(self, encoded: np.ndarray, torch: Any, device: str) -> Any:
        if self.class_weight is None:
            return None
        counts = np.bincount(encoded, minlength=len(self.classes_)).astype(
            np.float64
        )
        if np.any(counts <= 0):
            raise ValueError("TABM_CLASS_WEIGHT_MISSING_CLASS")
        weights = len(encoded) / (len(self.classes_) * counts)
        if self.class_weight == "sqrt_balanced":
            # Full inverse-frequency weighting can let the very rare Buy/Sell
            # classes dominate a 98% Flat market dataset.  The square-root
            # variant preserves minority-class signal without manufacturing
            # synthetic time-series samples or exploding the loss scale.
            weights = np.sqrt(weights)
            sample_mean = float(np.sum(weights * counts) / len(encoded))
            weights = weights / max(sample_mean, np.finfo(np.float64).eps)
        return torch.as_tensor(weights, dtype=torch.float32, device=device)

    def fit(
        self,
        features: np.ndarray | list[list[float]],
        labels: np.ndarray | list[Any],
        sample_weight: np.ndarray | list[float] | None = None,
    ) -> "TabMClassifier":
        self._validate_hyperparameters()
        values = self._prepare_features(features, fitting=True)
        targets = np.asarray(labels)
        if targets.ndim != 1 or len(targets) != len(values):
            raise ValueError("TABM_FEATURE_LABEL_LENGTH_MISMATCH")
        weights = (
            np.ones(len(values), dtype=np.float64)
            if sample_weight is None
            else np.asarray(sample_weight, dtype=np.float64)
        )
        if (
            weights.ndim != 1
            or len(weights) != len(values)
            or not np.isfinite(weights).all()
            or np.any(weights <= 0)
        ):
            raise ValueError("TABM_SAMPLE_WEIGHT_INVALID")
        weights = weights / max(float(np.mean(weights)), np.finfo(np.float64).eps)
        self.classes_, encoded = np.unique(targets, return_inverse=True)
        if len(self.classes_) < 2:
            raise ValueError("TABM_REQUIRES_AT_LEAST_TWO_CLASSES")
        encoded = encoded.astype(np.int64, copy=False)

        torch, TabM = self._dependencies()
        configure_torch_runtime(torch, self.num_threads)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True

        resolved_device = self._resolve_device(torch)
        self.model_ = TabM.make(
            n_num_features=self.n_features_in_,
            d_out=len(self.classes_),
            k=self.ensemble_size,
            n_blocks=self.n_blocks,
            d_block=self.d_block,
            dropout=float(self.dropout),
            arch_type="tabm",
        ).to(resolved_device)
        optimizer = torch.optim.AdamW(
            self.model_.parameters(),
            lr=float(self.learning_rate),
            weight_decay=float(self.weight_decay),
        )
        class_weights = self._class_weights(
            encoded,
            torch,
            resolved_device,
        )
        rng = np.random.default_rng(self.seed)
        self.loss_history_ = []
        self.model_.train()
        for _ in range(self.epochs):
            permutation = rng.permutation(len(values))
            loss_sum = 0.0
            weight_sum = 0.0
            for start in range(0, len(values), self.batch_size):
                batch_indices = permutation[start : start + self.batch_size]
                batch_features = torch.as_tensor(
                    values[batch_indices],
                    dtype=torch.float32,
                    device=resolved_device,
                )
                batch_targets = torch.as_tensor(
                    encoded[batch_indices],
                    dtype=torch.long,
                    device=resolved_device,
                )
                batch_weights = torch.as_tensor(
                    weights[batch_indices],
                    dtype=torch.float32,
                    device=resolved_device,
                )
                optimizer.zero_grad(set_to_none=True)
                logits = self.model_(x_num=batch_features)
                repeated_targets = batch_targets[:, None].expand(
                    -1,
                    self.ensemble_size,
                )
                per_member_loss = torch.nn.functional.cross_entropy(
                    logits.reshape(-1, len(self.classes_)),
                    repeated_targets.reshape(-1),
                    weight=class_weights,
                    reduction="none",
                )
                per_sample_loss = per_member_loss.reshape(
                    -1, self.ensemble_size
                ).mean(dim=1)
                loss = (per_sample_loss * batch_weights).sum() / batch_weights.sum()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model_.parameters(), 1.0)
                optimizer.step()
                batch_weight_sum = float(batch_weights.sum().detach().cpu())
                loss_sum += float(loss.detach().cpu()) * batch_weight_sum
                weight_sum += batch_weight_sum
            self.loss_history_.append(loss_sum / max(weight_sum, 1e-12))

        self.model_.eval()
        self.model_.to("cpu")
        self.research_only_ = True
        self.deployment_stage_ = self.deployment_stage
        self.final_trade_decision_ = self.final_trade_decision
        self.architecture_ = "TabM"
        self.parameter_count_ = int(
            sum(parameter.numel() for parameter in self.model_.parameters())
        )
        self.ensemble_size_ = self.ensemble_size
        self.device_used_for_training_ = resolved_device
        self.library_versions_ = {
            "torch": str(torch.__version__),
            "tabm": version("tabm"),
        }
        self._prediction_lock = RLock()
        return self

    def predict_proba(
        self,
        features: np.ndarray | list[list[float]],
    ) -> np.ndarray:
        values = self._prepare_features(features, fitting=False)
        torch, _ = self._dependencies()
        resolved_device = self._resolve_device(torch)
        output: list[np.ndarray] = []
        if not hasattr(self, "_prediction_lock"):
            self._prediction_lock = RLock()
        with self._prediction_lock:
            self.model_.to(resolved_device)
            self.model_.eval()
            try:
                with torch.inference_mode():
                    for start in range(0, len(values), self.batch_size):
                        batch = torch.as_tensor(
                            values[start : start + self.batch_size],
                            dtype=torch.float32,
                            device=resolved_device,
                        )
                        logits = self.model_(x_num=batch)
                        probabilities = torch.softmax(logits, dim=-1).mean(dim=1)
                        output.append(probabilities.cpu().numpy())
            finally:
                self.model_.to("cpu")
        probabilities = np.asarray(np.row_stack(output), dtype=np.float64)
        row_sums = probabilities.sum(axis=1, keepdims=True)
        if (
            not np.isfinite(probabilities).all()
            or not np.isfinite(row_sums).all()
            or np.any(row_sums <= 0)
        ):
            raise RuntimeError("TABM_PREDICTED_INVALID_PROBABILITIES")
        # Torch computes softmax in float32.  Averaging the TabM ensemble can
        # therefore leave rows a few ulps away from one, which newer sklearn
        # versions correctly flag during log-loss/calibration evaluation.
        return probabilities / row_sums

    def predict(
        self,
        features: np.ndarray | list[list[float]],
    ) -> np.ndarray:
        indices = np.argmax(self.predict_proba(features), axis=1)
        return self.classes_[indices]

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state.pop("_prediction_lock", None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._prediction_lock = RLock()
