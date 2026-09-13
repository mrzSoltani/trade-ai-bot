from __future__ import annotations

from threading import RLock
from typing import Any

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin


_FAST_PROFIT_ARRIVAL_TARGETS = (
    "fast_profit_bars_to_1r",
    "fast_profit_bars_to_1p5r",
    "fast_profit_bars_to_2r",
)
_FAST_PROFIT_REGRESSION_TARGETS = (
    "max_favorable_move_r",
    "max_adverse_move_r",
)
_FAST_PROFIT_CDF_HIERARCHY_CONTRACT_VERSION = (
    "fast-profit-nested-cdf-hierarchy-v1"
)


class _CausalResidualBlock(torch.nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        kernel_size: int,
        dilation: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.left_padding = (kernel_size - 1) * dilation
        self.conv1 = torch.nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            dilation=dilation,
        )
        self.conv2 = torch.nn.Conv1d(
            out_channels,
            out_channels,
            kernel_size,
            dilation=dilation,
        )
        self.dropout = torch.nn.Dropout(dropout)
        self.activation = torch.nn.GELU()
        self.residual = (
            torch.nn.Identity()
            if in_channels == out_channels
            else torch.nn.Conv1d(in_channels, out_channels, 1)
        )

    def _causal_conv(self, layer: Any, values: Any) -> Any:
        return layer(torch.nn.functional.pad(values, (self.left_padding, 0)))

    def forward(self, values: Any) -> Any:
        residual = self.residual(values)
        values = self._causal_conv(self.conv1, values)
        values = self.dropout(self.activation(values))
        values = self._causal_conv(self.conv2, values)
        values = self.dropout(self.activation(values))
        return values + residual


class _TemporalConvNetwork(torch.nn.Module):
    def __init__(
        self,
        feature_count: int,
        class_count: int,
        *,
        hidden_channels: int,
        levels: int,
        kernel_size: int,
        dropout: float,
    ) -> None:
        super().__init__()
        blocks: list[Any] = []
        input_channels = feature_count
        for level in range(levels):
            blocks.append(
                _CausalResidualBlock(
                    input_channels,
                    hidden_channels,
                    kernel_size=kernel_size,
                    dilation=2**level,
                    dropout=dropout,
                )
            )
            input_channels = hidden_channels
        self.encoder = torch.nn.Sequential(*blocks)
        self.normalization = torch.nn.LayerNorm(hidden_channels)
        self.classifier = torch.nn.Linear(hidden_channels, class_count)
        self.representation_dim = hidden_channels

    def encode(self, values: Any) -> Any:
        encoded = self.encoder(values)
        final_state = encoded[:, :, -1]
        return self.normalization(final_state)

    def forward(self, values: Any) -> Any:
        return self.classifier(self.encode(values))


class TemporalConvClassifier(ClassifierMixin, BaseEstimator):
    """Deterministic, fold-normalized causal TCN research challenger.

    The sklearn-compatible surface lets the existing purged walk-forward
    evaluator train one fresh network per fold and seed. Inputs are flattened
    ``[batch, time * feature]`` arrays produced by the gap-safe sequence
    builder. The estimator also accepts ``[batch, time, feature]`` at
    inference. It never carries execution authority.
    """

    research_only = True
    deployment_stage = "challenger_shadow"
    final_trade_decision = False

    def __init__(
        self,
        *,
        sequence_length: int = 64,
        feature_count: int = 1,
        hidden_channels: int = 32,
        levels: int = 5,
        kernel_size: int = 3,
        dropout: float = 0.1,
        epochs: int = 20,
        batch_size: int = 256,
        learning_rate: float = 0.001,
        weight_decay: float = 0.00001,
        class_weight: str | None = "sqrt_balanced",
        pretrain_epochs: int = 0,
        pretrain_mask_ratio: float = 0.15,
        auxiliary_loss_weight: float = 0.35,
        device: str = "auto",
        num_threads: int = 2,
        seed: int = 42,
    ) -> None:
        self.sequence_length = sequence_length
        self.feature_count = feature_count
        self.hidden_channels = hidden_channels
        self.levels = levels
        self.kernel_size = kernel_size
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.class_weight = class_weight
        self.pretrain_epochs = pretrain_epochs
        self.pretrain_mask_ratio = pretrain_mask_ratio
        self.auxiliary_loss_weight = auxiliary_loss_weight
        self.device = device
        self.num_threads = num_threads
        self.seed = seed

    @staticmethod
    def _dependency() -> Any:
        return torch

    def _validate_common_hyperparameters(self) -> None:
        integer_ranges = {
            "sequence_length": (self.sequence_length, 2, 4_096),
            "feature_count": (self.feature_count, 1, 4_096),
            "epochs": (self.epochs, 1, 2_000),
            "batch_size": (self.batch_size, 2, 65_536),
            "num_threads": (self.num_threads, 1, 64),
            "seed": (self.seed, 0, 2_147_483_647),
        }
        for name, (value, minimum, maximum) in integer_ranges.items():
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or not minimum <= value <= maximum
            ):
                raise ValueError(f"TEMPORAL_CNN_{name.upper()}_OUT_OF_RANGE")
        if not 0 <= float(self.dropout) < 1:
            raise ValueError("TEMPORAL_CNN_DROPOUT_OUT_OF_RANGE")
        if not 0 < float(self.learning_rate) <= 0.1:
            raise ValueError("TEMPORAL_CNN_LEARNING_RATE_OUT_OF_RANGE")
        if not 0 <= float(self.weight_decay) <= 0.1:
            raise ValueError("TEMPORAL_CNN_WEIGHT_DECAY_OUT_OF_RANGE")
        if self.class_weight not in (None, "balanced", "sqrt_balanced"):
            raise ValueError("TEMPORAL_CNN_CLASS_WEIGHT_UNSUPPORTED")
        if self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError("TEMPORAL_CNN_DEVICE_UNSUPPORTED")

    def _validate_hyperparameters(self) -> None:
        self._validate_common_hyperparameters()
        integer_ranges = {
            "hidden_channels": (self.hidden_channels, 4, 2_048),
            "levels": (self.levels, 1, 12),
            "kernel_size": (self.kernel_size, 2, 15),
        }
        for name, (value, minimum, maximum) in integer_ranges.items():
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or not minimum <= value <= maximum
            ):
                raise ValueError(f"TEMPORAL_CNN_{name.upper()}_OUT_OF_RANGE")
        receptive_field = 1 + (
            2 * (self.kernel_size - 1) * ((2**self.levels) - 1)
        )
        if receptive_field < self.sequence_length:
            raise ValueError(
                "TEMPORAL_CNN_RECEPTIVE_FIELD_SHORTER_THAN_SEQUENCE"
            )

    def _build_network(self, class_count: int) -> Any:
        return _TemporalConvNetwork(
            self.feature_count,
            class_count,
            hidden_channels=self.hidden_channels,
            levels=self.levels,
            kernel_size=self.kernel_size,
            dropout=float(self.dropout),
        )

    def _set_architecture_metadata(self) -> None:
        self.architecture_ = "CausalTCN"
        self.receptive_field_ = 1 + (
            2 * (self.kernel_size - 1) * ((2**self.levels) - 1)
        )

    def _resolve_device(self, torch: Any, *, for_training: bool = False) -> str:
        # Artifacts are portable by default: an explicit CUDA choice controls
        # training, but inference resolves against the host that loads the
        # artifact. This prevents a GPU-trained challenger from becoming
        # unreadable on a CPU-only inference service.
        requested_device = self.device if for_training else "auto"
        if requested_device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        if requested_device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("TEMPORAL_CNN_CUDA_REQUESTED_BUT_UNAVAILABLE")
        return requested_device

    def _reshape(
        self,
        features: np.ndarray | list[list[float]] | list[list[list[float]]],
    ) -> np.ndarray:
        values = np.asarray(features, dtype=np.float32)
        if values.ndim == 2:
            expected = self.sequence_length * self.feature_count
            if values.shape[1] != expected:
                raise ValueError("TEMPORAL_CNN_FLATTENED_FEATURE_COUNT_MISMATCH")
            values = values.reshape(
                len(values),
                self.sequence_length,
                self.feature_count,
            )
        elif values.ndim == 3:
            if values.shape[1:] != (self.sequence_length, self.feature_count):
                raise ValueError("TEMPORAL_CNN_SEQUENCE_SHAPE_MISMATCH")
        else:
            raise ValueError("TEMPORAL_CNN_FEATURES_MUST_BE_2D_OR_3D")
        if len(values) == 0 or not np.isfinite(values).all():
            raise ValueError("TEMPORAL_CNN_FEATURES_MUST_BE_NONEMPTY_AND_FINITE")
        return values

    def _prepare_features(
        self,
        features: np.ndarray | list[list[float]] | list[list[list[float]]],
        *,
        fitting: bool,
    ) -> np.ndarray:
        values = self._reshape(features)
        if fitting:
            # Fit on every timestep of the current training fold only. The
            # walk-forward evaluator clones this estimator for every fold.
            self.feature_mean_ = values.mean(
                axis=(0, 1),
                dtype=np.float64,
            ).astype(np.float32)
            scale = values.std(
                axis=(0, 1),
                dtype=np.float64,
            ).astype(np.float32)
            self.feature_scale_ = np.where(scale > 1e-7, scale, 1.0).astype(
                np.float32
            )
        elif not hasattr(self, "model_"):
            raise RuntimeError("TEMPORAL_CNN_ESTIMATOR_NOT_FITTED")
        normalized = (values - self.feature_mean_[None, None, :]) / (
            self.feature_scale_[None, None, :]
        )
        # torch Conv1d expects [batch, channel, time].
        return np.ascontiguousarray(normalized.transpose(0, 2, 1))

    def _class_weights(self, encoded: np.ndarray, torch: Any, device: str) -> Any:
        if self.class_weight is None:
            return None
        counts = np.bincount(encoded, minlength=len(self.classes_)).astype(
            np.float64
        )
        if np.any(counts <= 0):
            raise ValueError("TEMPORAL_CNN_CLASS_WEIGHT_MISSING_CLASS")
        weights = len(encoded) / (len(self.classes_) * counts)
        if self.class_weight == "sqrt_balanced":
            weights = np.sqrt(weights)
            sample_mean = float(np.sum(weights * counts) / len(encoded))
            weights = weights / max(sample_mean, np.finfo(np.float64).eps)
        return torch.as_tensor(weights, dtype=torch.float32, device=device)

    def fit(
        self,
        features: np.ndarray | list[list[float]],
        labels: np.ndarray | list[Any],
        sample_weight: np.ndarray | list[float] | None = None,
    ) -> "TemporalConvClassifier":
        self._validate_hyperparameters()
        values = self._prepare_features(features, fitting=True)
        targets = np.asarray(labels)
        if targets.ndim != 1 or len(targets) != len(values):
            raise ValueError("TEMPORAL_CNN_FEATURE_LABEL_LENGTH_MISMATCH")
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
            raise ValueError("TEMPORAL_CNN_SAMPLE_WEIGHT_INVALID")
        weights = weights / max(float(np.mean(weights)), np.finfo(np.float64).eps)
        self.classes_, encoded = np.unique(targets, return_inverse=True)
        if len(self.classes_) < 2:
            raise ValueError("TEMPORAL_CNN_REQUIRES_AT_LEAST_TWO_CLASSES")
        encoded = encoded.astype(np.int64, copy=False)

        torch = self._dependency()
        torch.set_num_threads(self.num_threads)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True

        resolved_device = self._resolve_device(torch, for_training=True)
        if resolved_device == "cpu" and hasattr(torch.backends, "mkldnn"):
            # Some Windows oneDNN builds fail to materialize small Conv1d
            # primitives. The native CPU path is deterministic and portable.
            torch.backends.mkldnn.enabled = False
        self.model_ = self._build_network(len(self.classes_)).to(resolved_device)
        optimizer = torch.optim.AdamW(
            self.model_.parameters(),
            lr=float(self.learning_rate),
            weight_decay=float(self.weight_decay),
        )
        class_weights = self._class_weights(encoded, torch, resolved_device)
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
                logits = self.model_(batch_features)
                loss = torch.nn.functional.cross_entropy(
                    logits,
                    batch_targets,
                    weight=class_weights,
                    reduction="none",
                )
                loss = (loss * batch_weights).sum() / batch_weights.sum()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model_.parameters(), 1.0)
                optimizer.step()
                batch_weight_sum = float(batch_weights.sum().detach().cpu())
                loss_sum += float(loss.detach().cpu()) * batch_weight_sum
                weight_sum += batch_weight_sum
            self.loss_history_.append(loss_sum / max(weight_sum, 1e-12))

        self.model_.eval()
        self.model_.to("cpu")
        self.n_features_in_ = self.sequence_length * self.feature_count
        self.research_only_ = True
        self.deployment_stage_ = self.deployment_stage
        self.final_trade_decision_ = self.final_trade_decision
        self.parameter_count_ = int(
            sum(parameter.numel() for parameter in self.model_.parameters())
        )
        self._set_architecture_metadata()
        self.device_used_for_training_ = resolved_device
        self.library_versions_ = {"torch": str(torch.__version__)}
        self._prediction_lock = RLock()
        return self

    def predict_proba(
        self,
        features: np.ndarray | list[list[float]] | list[list[list[float]]],
    ) -> np.ndarray:
        values = self._prepare_features(features, fitting=False)
        torch = self._dependency()
        resolved_device = self._resolve_device(torch)
        if resolved_device == "cpu" and hasattr(torch.backends, "mkldnn"):
            torch.backends.mkldnn.enabled = False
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
                        output.append(
                            torch.softmax(self.model_(batch), dim=-1)
                            .cpu()
                            .numpy()
                        )
            finally:
                self.model_.to("cpu")
        probabilities = np.asarray(np.row_stack(output), dtype=np.float64)
        return probabilities / probabilities.sum(axis=1, keepdims=True)

    def predict_auxiliary(
        self,
        features: np.ndarray | list[list[float]] | list[list[list[float]]],
    ) -> dict[str, Any]:
        """Read Shadow-only fast-profit heads from a versioned artifact."""

        contract = getattr(self, "fast_profit_auxiliary_contract_", None)
        if (
            not isinstance(contract, dict)
            or contract.get("version") != "fast-profit-multitask-sequence-v1"
            or not hasattr(self, "model_")
            or not hasattr(self.model_, "auxiliary_heads")
        ):
            raise RuntimeError("FAST_PROFIT_AUXILIARY_HEADS_NOT_FITTED")
        required_heads = {
            "tradeability",
            "fast_profit_direction",
            "fast_profit_bars_to_1r",
        }
        if not required_heads.issubset(self.model_.auxiliary_heads.keys()):
            raise RuntimeError("FAST_PROFIT_AUXILIARY_HEAD_CONTRACT_INVALID")
        values = self._prepare_features(features, fitting=False)
        torch = self._dependency()
        resolved_device = self._resolve_device(torch)
        if resolved_device == "cpu" and hasattr(torch.backends, "mkldnn"):
            torch.backends.mkldnn.enabled = False
        chunks: dict[str, list[np.ndarray]] = {
            name: [] for name in self.model_.auxiliary_heads
        }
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
                        representation = self.model_.encode(batch)
                        for name, head in self.model_.auxiliary_heads.items():
                            logits = head(representation)
                            if name in _FAST_PROFIT_REGRESSION_TARGETS:
                                prediction = torch.expm1(
                                    logits.squeeze(-1).clamp(max=10)
                                ).clamp_min(0)
                            else:
                                prediction = torch.softmax(logits, dim=-1)
                            chunks[name].append(prediction.cpu().numpy())
            finally:
                self.model_.to("cpu")

        output: dict[str, Any] = {
            "contract_version": "fast-profit-multitask-sequence-v1",
            "cdf_hierarchy_contract_version": (
                _FAST_PROFIT_CDF_HIERARCHY_CONTRACT_VERSION
            ),
            "research_only": True,
            "execution_allowed": False,
        }
        tradeability = np.asarray(
            np.concatenate(chunks["tradeability"], axis=0),
            dtype=np.float64,
        )
        direction_probabilities = np.asarray(
            np.concatenate(chunks["fast_profit_direction"], axis=0),
            dtype=np.float64,
        )
        if (
            tradeability.shape != (len(values), 2)
            or direction_probabilities.shape != (len(values), 3)
            or not np.isfinite(tradeability).all()
            or not np.isfinite(direction_probabilities).all()
        ):
            raise RuntimeError("FAST_PROFIT_AUXILIARY_OUTPUT_INVALID")
        output["tradeability_probability"] = tradeability[:, 1]
        output["fast_direction_probabilities"] = direction_probabilities
        output["predicted_fast_direction"] = (
            np.argmax(direction_probabilities, axis=1).astype(np.int8) - 1
        )
        raw_arrival_probabilities = {
            name: np.asarray(np.concatenate(chunks[name], axis=0), dtype=np.float64)
            for name in _FAST_PROFIT_ARRIVAL_TARGETS
            if name in chunks
        }
        arrival_probabilities, hierarchy_projection_applied = (
            self._project_fast_profit_arrival_hierarchy(
                raw_arrival_probabilities,
                len(values),
            )
        )
        output["cdf_hierarchy_projection_applied"] = (
            hierarchy_projection_applied
        )
        for name in _FAST_PROFIT_ARRIVAL_TARGETS:
            probabilities = arrival_probabilities.get(name)
            if probabilities is None:
                continue
            suffix = {
                "fast_profit_bars_to_1r": "1r",
                "fast_profit_bars_to_1p5r": "1p5r",
                "fast_profit_bars_to_2r": "2r",
            }[name]
            output[f"first_arrival_probabilities_{suffix}"] = probabilities
            output[f"target_cdf_{suffix}"] = np.cumsum(
                probabilities[:, 1:],
                axis=1,
            )
            if name == "fast_profit_bars_to_1r":
                expectation_classes = np.arange(6, dtype=np.float64)
                expectation_classes[0] = 6.0
                output["expected_bars_to_1r"] = (
                    probabilities @ expectation_classes
                )
                output["predicted_bars_to_1r"] = np.argmax(
                    probabilities,
                    axis=1,
                ).astype(np.int8)
                target_probability = 1.0 - probabilities[:, 0]
                side_total = np.maximum(
                    direction_probabilities[:, 0]
                    + direction_probabilities[:, 2],
                    np.finfo(np.float64).eps,
                )
                short_target = (
                    target_probability * direction_probabilities[:, 0] / side_total
                )
                long_target = (
                    target_probability * direction_probabilities[:, 2] / side_total
                )
                output["event_probabilities"] = np.column_stack(
                    (probabilities[:, 0], short_target, long_target)
                )
        for name in _FAST_PROFIT_REGRESSION_TARGETS:
            if name not in chunks:
                continue
            values_out = np.asarray(
                np.concatenate(chunks[name], axis=0),
                dtype=np.float64,
            )
            if values_out.shape != (len(values),) or not np.isfinite(
                values_out
            ).all():
                raise RuntimeError("FAST_PROFIT_AUXILIARY_OUTPUT_INVALID")
            output[
                "mfe_r" if name == "max_favorable_move_r" else "mae_r"
            ] = values_out
        return output

    @staticmethod
    def _project_fast_profit_arrival_hierarchy(
        raw: dict[str, np.ndarray],
        sample_count: int,
    ) -> tuple[dict[str, np.ndarray], bool]:
        """Project harder-target CDFs below their nearest easier target."""

        projected: dict[str, np.ndarray] = {}
        upper_cdf: np.ndarray | None = None
        projection_applied = False
        for name in _FAST_PROFIT_ARRIVAL_TARGETS:
            probabilities = raw.get(name)
            if probabilities is None:
                continue
            probabilities = np.asarray(probabilities, dtype=np.float64)
            if (
                probabilities.shape != (sample_count, 6)
                or not np.isfinite(probabilities).all()
                or np.any(probabilities < 0)
            ):
                raise RuntimeError("FAST_PROFIT_AUXILIARY_OUTPUT_INVALID")
            row_sums = probabilities.sum(axis=1, keepdims=True)
            if np.any(row_sums <= 0):
                raise RuntimeError("FAST_PROFIT_AUXILIARY_OUTPUT_INVALID")
            probabilities = probabilities / row_sums
            cdf = np.cumsum(probabilities[:, 1:], axis=1)
            if upper_cdf is not None:
                constrained = np.minimum(cdf, upper_cdf)
                projection_applied = projection_applied or bool(
                    np.any(constrained < cdf - 1e-12)
                )
                cdf = constrained
            upper_cdf = cdf
            bar_probabilities = np.diff(
                np.column_stack((np.zeros(sample_count), cdf)),
                axis=1,
            )
            reconstructed = np.column_stack(
                (1.0 - cdf[:, -1], bar_probabilities)
            )
            if (
                not np.isfinite(reconstructed).all()
                or np.any(reconstructed < -1e-10)
            ):
                raise RuntimeError("FAST_PROFIT_CDF_HIERARCHY_PROJECTION_INVALID")
            reconstructed = np.clip(reconstructed, 0.0, 1.0)
            reconstructed /= reconstructed.sum(axis=1, keepdims=True)
            projected[name] = reconstructed
        if "fast_profit_bars_to_1r" not in projected:
            raise RuntimeError("FAST_PROFIT_AUXILIARY_HEAD_CONTRACT_INVALID")
        return projected, projection_applied

    def predict(
        self,
        features: np.ndarray | list[list[float]] | list[list[list[float]]],
    ) -> np.ndarray:
        indices = np.argmax(self.predict_proba(features), axis=1)
        return self.classes_[indices]

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state.pop("_prediction_lock", None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        # Historical sequence artifacts predate the optional research heads.
        # Populate new constructor attributes without changing their main
        # classifier or pretending that auxiliary evidence exists.
        self.pretrain_epochs = getattr(self, "pretrain_epochs", 0)
        self.pretrain_mask_ratio = getattr(self, "pretrain_mask_ratio", 0.15)
        self.auxiliary_loss_weight = getattr(
            self,
            "auxiliary_loss_weight",
            0.35,
        )
        self.fast_profit_auxiliary_contract_ = getattr(
            self,
            "fast_profit_auxiliary_contract_",
            None,
        )
        self._prediction_lock = RLock()
