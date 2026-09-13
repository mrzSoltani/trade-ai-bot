from __future__ import annotations

from threading import RLock
from typing import Any

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin

from .resource_control import configure_torch_runtime


_FAST_PROFIT_ARRIVAL_TARGETS = (
    "fast_profit_bars_to_1r",
    "fast_profit_bars_to_1p5r",
    "fast_profit_bars_to_2r",
)
_FAST_PROFIT_REGRESSION_TARGETS = (
    "max_favorable_move_r",
    "max_adverse_move_r",
)
_FAST_PROFIT_REQUIRED_TARGETS = (
    "fast_profit_bars_to_1r",
    "fast_profit_direction",
)
_FAST_PROFIT_ALLOWED_TARGETS = frozenset(
    (*_FAST_PROFIT_ARRIVAL_TARGETS, *_FAST_PROFIT_REGRESSION_TARGETS,
     "fast_profit_direction")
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
            "pretrain_epochs": (self.pretrain_epochs, 0, 500),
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
        if not 0 < float(self.pretrain_mask_ratio) <= 0.75:
            raise ValueError("TEMPORAL_CNN_PRETRAIN_MASK_RATIO_OUT_OF_RANGE")
        if not 0 <= float(self.auxiliary_loss_weight) <= 2:
            raise ValueError("TEMPORAL_CNN_AUXILIARY_LOSS_WEIGHT_OUT_OF_RANGE")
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

    @staticmethod
    def _task_class_weights(
        encoded: np.ndarray,
        class_count: int,
        torch: Any,
        device: str,
    ) -> Any:
        counts = np.bincount(encoded, minlength=class_count).astype(np.float64)
        observed = counts > 0
        weights = np.zeros(class_count, dtype=np.float64)
        weights[observed] = np.sqrt(
            len(encoded) / (max(1, int(observed.sum())) * counts[observed])
        )
        normalizer = float(np.sum(weights * counts) / max(1, len(encoded)))
        if normalizer > 0:
            weights /= normalizer
        return torch.as_tensor(weights, dtype=torch.float32, device=device)

    @staticmethod
    def _prepare_auxiliary_targets(
        auxiliary_targets: dict[str, np.ndarray | list[Any]] | None,
        sample_count: int,
    ) -> dict[str, np.ndarray] | None:
        if auxiliary_targets is None:
            return None
        unknown = set(auxiliary_targets) - _FAST_PROFIT_ALLOWED_TARGETS
        if unknown:
            raise ValueError("FAST_PROFIT_AUXILIARY_TARGET_UNKNOWN")
        if any(name not in auxiliary_targets for name in _FAST_PROFIT_REQUIRED_TARGETS):
            raise ValueError("FAST_PROFIT_AUXILIARY_REQUIRED_TARGET_MISSING")
        prepared: dict[str, np.ndarray] = {}
        for name, source in auxiliary_targets.items():
            values = np.asarray(source)
            if values.ndim != 1 or len(values) != sample_count:
                raise ValueError("FAST_PROFIT_AUXILIARY_TARGET_LENGTH_MISMATCH")
            if name in _FAST_PROFIT_ARRIVAL_TARGETS:
                numeric = np.asarray(source, dtype=np.float64)
                if (
                    not np.isfinite(numeric).all()
                    or np.any(numeric < 0)
                    or np.any(numeric > 5)
                    or not np.equal(numeric, np.floor(numeric)).all()
                ):
                    raise ValueError("FAST_PROFIT_ARRIVAL_TARGET_INVALID")
                prepared[name] = numeric.astype(np.int64)
            elif name == "fast_profit_direction":
                numeric = np.asarray(source, dtype=np.float64)
                if (
                    not np.isfinite(numeric).all()
                    or not np.isin(numeric, (-1, 0, 1)).all()
                ):
                    raise ValueError("FAST_PROFIT_DIRECTION_TARGET_INVALID")
                prepared[name] = numeric.astype(np.int64)
            else:
                numeric = np.asarray(source, dtype=np.float64)
                if not np.isfinite(numeric).all() or np.any(numeric < 0):
                    raise ValueError("FAST_PROFIT_EXCURSION_TARGET_INVALID")
                prepared[name] = numeric.astype(np.float32)

        bars_to_1r = prepared["fast_profit_bars_to_1r"]
        direction = prepared["fast_profit_direction"]
        if not np.array_equal(direction != 0, bars_to_1r != 0):
            raise ValueError("FAST_PROFIT_DIRECTION_ACTIVITY_MISMATCH")
        previous = bars_to_1r
        for name in _FAST_PROFIT_ARRIVAL_TARGETS[1:]:
            current = prepared.get(name)
            if current is None:
                continue
            invalid = (current > 0) & ((previous == 0) | (current < previous))
            if np.any(invalid):
                raise ValueError("FAST_PROFIT_ARRIVAL_HIERARCHY_INVALID")
            previous = current
        return prepared

    @staticmethod
    def _auxiliary_head_dimensions(
        targets: dict[str, np.ndarray],
    ) -> dict[str, int]:
        dimensions = {
            "tradeability": 2,
            "fast_profit_direction": 3,
        }
        for name in _FAST_PROFIT_ARRIVAL_TARGETS:
            if name in targets:
                dimensions[name] = 6
        for name in _FAST_PROFIT_REGRESSION_TARGETS:
            if name in targets:
                dimensions[name] = 1
        return dimensions

    def _pretrain_shared_encoder(
        self,
        values: np.ndarray,
        weights: np.ndarray,
        torch: Any,
        device: str,
    ) -> list[float]:
        """Causal denoising pretraining on the current fit slice only.

        The corrupted context never contains future rows.  The shared encoder
        reconstructs masked features of the final (decision) timestep; the
        temporary reconstruction head is discarded before supervised fitting.
        Because sklearn clones and fits one model per fold, this method cannot
        see calibration, validation, embargo or locked-holdout observations.
        """

        if self.pretrain_epochs == 0:
            return []
        representation_dim = int(self.model_.representation_dim)
        reconstruction_head = torch.nn.Linear(
            representation_dim,
            self.feature_count,
        ).to(device)
        optimizer = torch.optim.AdamW(
            [*self.model_.parameters(), *reconstruction_head.parameters()],
            lr=float(self.learning_rate),
            weight_decay=float(self.weight_decay),
        )
        rng = np.random.default_rng(self.seed ^ 0x5EED5EED)
        history: list[float] = []
        self.model_.train()
        reconstruction_head.train()
        for _ in range(self.pretrain_epochs):
            permutation = rng.permutation(len(values))
            loss_sum = 0.0
            weight_sum = 0.0
            for start in range(0, len(values), self.batch_size):
                batch_indices = permutation[start : start + self.batch_size]
                original = values[batch_indices]
                mask = rng.random(original.shape) < float(self.pretrain_mask_ratio)
                # Every row must contribute at least one reconstruction target
                # at the causal decision timestep.
                empty = ~mask[:, :, -1].any(axis=1)
                if np.any(empty):
                    chosen = rng.integers(0, self.feature_count, size=int(empty.sum()))
                    mask[np.flatnonzero(empty), chosen, -1] = True
                corrupted = original.copy()
                corrupted[mask] = 0.0
                batch_features = torch.as_tensor(
                    corrupted,
                    dtype=torch.float32,
                    device=device,
                )
                target = torch.as_tensor(
                    original[:, :, -1],
                    dtype=torch.float32,
                    device=device,
                )
                target_mask = torch.as_tensor(
                    mask[:, :, -1],
                    dtype=torch.float32,
                    device=device,
                )
                batch_weights = torch.as_tensor(
                    weights[batch_indices],
                    dtype=torch.float32,
                    device=device,
                )
                optimizer.zero_grad(set_to_none=True)
                reconstruction = reconstruction_head(
                    self.model_.encode(batch_features)
                )
                squared = (reconstruction - target).square() * target_mask
                per_sample = squared.sum(dim=1) / target_mask.sum(dim=1).clamp_min(1)
                loss = (per_sample * batch_weights).sum() / batch_weights.sum()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [*self.model_.parameters(), *reconstruction_head.parameters()],
                    1.0,
                )
                optimizer.step()
                batch_weight_sum = float(batch_weights.sum().detach().cpu())
                loss_sum += float(loss.detach().cpu()) * batch_weight_sum
                weight_sum += batch_weight_sum
            history.append(loss_sum / max(weight_sum, 1e-12))
        del reconstruction_head
        return history

    def _install_auxiliary_heads(
        self,
        targets: dict[str, np.ndarray] | None,
        torch: Any,
        device: str,
    ) -> dict[str, Any]:
        if targets is None:
            return {}
        dimensions = self._auxiliary_head_dimensions(targets)
        representation_dim = int(self.model_.representation_dim)
        self.model_.auxiliary_heads = torch.nn.ModuleDict(
            {
                name: torch.nn.Linear(representation_dim, output_dim)
                for name, output_dim in dimensions.items()
            }
        ).to(device)
        class_weights: dict[str, Any] = {
            "tradeability": self._task_class_weights(
                (targets["fast_profit_bars_to_1r"] > 0).astype(np.int64),
                2,
                torch,
                device,
            ),
            "fast_profit_direction": self._task_class_weights(
                targets["fast_profit_direction"] + 1,
                3,
                torch,
                device,
            ),
        }
        for name in _FAST_PROFIT_ARRIVAL_TARGETS:
            if name in targets:
                class_weights[name] = self._task_class_weights(
                    targets[name],
                    6,
                    torch,
                    device,
                )
        return class_weights

    def _auxiliary_batch_losses(
        self,
        representation: Any,
        targets: dict[str, np.ndarray],
        batch_indices: np.ndarray,
        batch_weights: Any,
        class_weights: dict[str, Any],
        torch: Any,
        device: str,
    ) -> dict[str, Any]:
        heads = self.model_.auxiliary_heads
        output: dict[str, Any] = {}
        arrival_cdfs: dict[str, Any] = {}

        def weighted(losses: Any) -> Any:
            return (losses * batch_weights).sum() / batch_weights.sum()

        activity = torch.as_tensor(
            (targets["fast_profit_bars_to_1r"][batch_indices] > 0).astype(np.int64),
            dtype=torch.long,
            device=device,
        )
        output["tradeability"] = weighted(
            torch.nn.functional.cross_entropy(
                heads["tradeability"](representation),
                activity,
                weight=class_weights["tradeability"],
                reduction="none",
            )
        )
        direction = torch.as_tensor(
            targets["fast_profit_direction"][batch_indices] + 1,
            dtype=torch.long,
            device=device,
        )
        output["fast_profit_direction"] = weighted(
            torch.nn.functional.cross_entropy(
                heads["fast_profit_direction"](representation),
                direction,
                weight=class_weights["fast_profit_direction"],
                reduction="none",
            )
        )
        for name in _FAST_PROFIT_ARRIVAL_TARGETS:
            if name not in targets:
                continue
            target = torch.as_tensor(
                targets[name][batch_indices],
                dtype=torch.long,
                device=device,
            )
            logits = heads[name](representation)
            output[name] = weighted(
                torch.nn.functional.cross_entropy(
                    logits,
                    target,
                    weight=class_weights[name],
                    reduction="none",
                )
            )
            arrival_cdfs[name] = torch.cumsum(
                torch.softmax(logits, dim=-1)[:, 1:],
                dim=1,
            )
        hierarchy_penalties: list[Any] = []
        upper_cdf: Any | None = None
        for name in _FAST_PROFIT_ARRIVAL_TARGETS:
            current_cdf = arrival_cdfs.get(name)
            if current_cdf is None:
                continue
            if upper_cdf is not None:
                # A harder target cannot be more likely to arrive by the same
                # bar than the nearest easier target.  Squared positive-part
                # violations are explicitly clipped, so this regularizer is
                # bounded to [0, 1] per observation and cannot dominate the
                # primary or auxiliary supervised objectives.
                violation = torch.relu(current_cdf - upper_cdf).clamp(max=1.0)
                hierarchy_penalties.append(violation.square().mean(dim=1))
            upper_cdf = current_cdf
        if hierarchy_penalties:
            output["cdf_hierarchy_consistency"] = weighted(
                torch.stack(hierarchy_penalties, dim=1).mean(dim=1)
            )
        for name in _FAST_PROFIT_REGRESSION_TARGETS:
            if name not in targets:
                continue
            target = torch.as_tensor(
                np.log1p(targets[name][batch_indices]),
                dtype=torch.float32,
                device=device,
            )
            prediction = heads[name](representation).squeeze(-1)
            output[name] = weighted(
                torch.nn.functional.smooth_l1_loss(
                    prediction,
                    target,
                    reduction="none",
                )
            )
        return output

    def fit(
        self,
        features: np.ndarray | list[list[float]],
        labels: np.ndarray | list[Any],
        sample_weight: np.ndarray | list[float] | None = None,
        auxiliary_targets: dict[str, np.ndarray | list[Any]] | None = None,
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
        prepared_auxiliary = self._prepare_auxiliary_targets(
            auxiliary_targets,
            len(values),
        )

        torch = self._dependency()
        configure_torch_runtime(torch, self.num_threads)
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
        self.pretraining_loss_history_ = self._pretrain_shared_encoder(
            values,
            weights,
            torch,
            resolved_device,
        )
        auxiliary_class_weights = self._install_auxiliary_heads(
            prepared_auxiliary,
            torch,
            resolved_device,
        )
        optimizer = torch.optim.AdamW(
            self.model_.parameters(),
            lr=float(self.learning_rate),
            weight_decay=float(self.weight_decay),
        )
        class_weights = self._class_weights(encoded, torch, resolved_device)
        rng = np.random.default_rng(self.seed)
        self.loss_history_ = []
        self.total_loss_history_ = []
        self.auxiliary_loss_history_ = (
            {
                name: []
                for name in self._auxiliary_head_dimensions(prepared_auxiliary)
            }
            if prepared_auxiliary is not None
            else {}
        )
        if prepared_auxiliary is not None and sum(
            name in prepared_auxiliary for name in _FAST_PROFIT_ARRIVAL_TARGETS
        ) >= 2:
            self.auxiliary_loss_history_["cdf_hierarchy_consistency"] = []
        self.model_.train()
        for epoch_index in range(self.epochs):
            permutation = rng.permutation(len(values))
            loss_sum = 0.0
            total_loss_sum = 0.0
            auxiliary_loss_sums = {
                name: 0.0 for name in self.auxiliary_loss_history_
            }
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
                representation = self.model_.encode(batch_features)
                logits = self.model_.classifier(representation)
                main_loss = torch.nn.functional.cross_entropy(
                    logits,
                    batch_targets,
                    weight=class_weights,
                    reduction="none",
                )
                main_loss = (
                    (main_loss * batch_weights).sum() / batch_weights.sum()
                )
                auxiliary_losses = (
                    self._auxiliary_batch_losses(
                        representation,
                        prepared_auxiliary,
                        batch_indices,
                        batch_weights,
                        auxiliary_class_weights,
                        torch,
                        resolved_device,
                    )
                    if prepared_auxiliary is not None
                    else {}
                )
                auxiliary_mean = (
                    torch.stack(tuple(auxiliary_losses.values())).mean()
                    if auxiliary_losses
                    else main_loss.new_zeros(())
                )
                total_loss = main_loss + (
                    float(self.auxiliary_loss_weight) * auxiliary_mean
                )
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model_.parameters(), 1.0)
                optimizer.step()
                batch_weight_sum = float(batch_weights.sum().detach().cpu())
                loss_sum += float(main_loss.detach().cpu()) * batch_weight_sum
                total_loss_sum += (
                    float(total_loss.detach().cpu()) * batch_weight_sum
                )
                for name, task_loss in auxiliary_losses.items():
                    auxiliary_loss_sums[name] += (
                        float(task_loss.detach().cpu()) * batch_weight_sum
                    )
                weight_sum += batch_weight_sum
            self.loss_history_.append(loss_sum / max(weight_sum, 1e-12))
            self.total_loss_history_.append(
                total_loss_sum / max(weight_sum, 1e-12)
            )
            for name, task_loss_sum in auxiliary_loss_sums.items():
                self.auxiliary_loss_history_[name].append(
                    task_loss_sum / max(weight_sum, 1e-12)
                )
            progress_callback = getattr(self, "training_progress_callback_", None)
            if callable(progress_callback):
                progress_callback(epoch_index + 1, self.epochs)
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
        self.fast_profit_auxiliary_contract_ = (
            {
                "version": "fast-profit-multitask-sequence-v1",
                "window_bars": 5,
                "arrival_classes": [0, 1, 2, 3, 4, 5],
                "zero_arrival_meaning": "not_reached_within_five_closed_m1_bars",
                "direction_classes": [-1, 0, 1],
                "tradeability_target": "unambiguous_1R_arrival_within_five_bars",
                "cdf_contract": "sum_exact_first_arrival_probabilities_bars_1_through_k",
                "cdf_hierarchy": {
                    "version": _FAST_PROFIT_CDF_HIERARCHY_CONTRACT_VERSION,
                    "order": "P_2R_by_t_le_P_1p5R_by_t_le_P_1R_by_t",
                    "training_penalty": "bounded_squared_positive_violation_v1",
                    "inference_projection": "conservative_elementwise_min_then_reconstruct_arrival_v1",
                    "worker_validation": "fail_closed_cross_tier_v1",
                },
                "regression_transform": "log1p_nonnegative_R_then_expm1",
                "shared_encoder": True,
                "symbol_aware": False,
                "session_aware": False,
                "xau_six_dollar_loss_authority": False,
                "research_only": True,
                "execution_allowed": False,
            }
            if prepared_auxiliary is not None
            else None
        )
        self.fast_profit_auxiliary_target_summary_ = (
            {
                name: (
                    {
                        "class_counts": {
                            str(int(value)): int(count)
                            for value, count in zip(
                                *np.unique(target, return_counts=True),
                                strict=True,
                            )
                        }
                    }
                    if name not in _FAST_PROFIT_REGRESSION_TARGETS
                    else {
                        "minimum": float(np.min(target)),
                        "maximum": float(np.max(target)),
                        "mean": float(np.mean(target)),
                    }
                )
                for name, target in (prepared_auxiliary or {}).items()
            }
            if prepared_auxiliary is not None
            else None
        )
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
        """Return Shadow-only fast-profit probabilities and excursion heads.

        Arrival arrays contain the mutually-exclusive exact first-arrival
        classes ``[no-hit, bar1, ..., bar5]``.  The corresponding CDF is the
        probability that the target has arrived by each bar 1..5.
        """

        if (
            not hasattr(self, "model_")
            or not hasattr(self.model_, "auxiliary_heads")
            or self.fast_profit_auxiliary_contract_ is None
        ):
            raise RuntimeError("FAST_PROFIT_AUXILIARY_HEADS_NOT_FITTED")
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
        output["tradeability_probability"] = tradeability[:, 1]
        direction_probabilities = np.asarray(
            np.concatenate(chunks["fast_profit_direction"], axis=0),
            dtype=np.float64,
        )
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
                arrival_classes = np.arange(6, dtype=np.float64)
                # Class zero is right-censored beyond the five-bar window.
                expectation_classes = arrival_classes.copy()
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
            if name in chunks:
                public_name = (
                    "mfe_r" if name == "max_favorable_move_r" else "mae_r"
                )
                output[public_name] = np.asarray(
                    np.concatenate(chunks[name], axis=0),
                    dtype=np.float64,
                )
        return output

    @staticmethod
    def _project_fast_profit_arrival_hierarchy(
        raw: dict[str, np.ndarray],
        sample_count: int,
    ) -> tuple[dict[str, np.ndarray], bool]:
        """Conservatively project exact-arrival distributions onto nested CDFs.

        The 1R distribution is the anchor.  Each harder target is clipped to
        the nearest available easier target at every bar, after which its
        mutually-exclusive first-arrival distribution is reconstructed.  This
        keeps both public representations coherent instead of publishing a CDF
        that disagrees with the associated exact-arrival probabilities.
        """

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
        self._prediction_lock = RLock()
