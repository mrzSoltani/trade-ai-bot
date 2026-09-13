from __future__ import annotations

from typing import Any

import torch

from .sequence_classifier import TemporalConvClassifier


class _PatchTSTLiteNetwork(torch.nn.Module):
    """Channel-independent patch encoder with a small cross-channel head."""

    def __init__(
        self,
        *,
        sequence_length: int,
        feature_count: int,
        class_count: int,
        patch_length: int,
        patch_stride: int,
        d_model: int,
        n_heads: int,
        encoder_layers: int,
        feedforward_multiplier: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.sequence_length = sequence_length
        self.feature_count = feature_count
        self.patch_length = patch_length
        self.patch_stride = patch_stride
        self.patch_count = 1 + (
            (sequence_length - patch_length) // patch_stride
        )
        self.patch_projection = torch.nn.Linear(patch_length, d_model)
        self.position = torch.nn.Parameter(
            torch.zeros(1, self.patch_count, d_model)
        )
        torch.nn.init.normal_(self.position, mean=0.0, std=0.02)
        layer = torch.nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * feedforward_multiplier,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = torch.nn.TransformerEncoder(
            layer,
            num_layers=encoder_layers,
            enable_nested_tensor=False,
        )
        self.normalization = torch.nn.LayerNorm(d_model)
        self.classifier = torch.nn.Linear(
            feature_count * d_model,
            class_count,
        )
        self.representation_dim = feature_count * d_model

    def encode(self, values: Any) -> Any:
        # values: [batch, feature, time]. Every transformer instance is shared
        # across channels, matching PatchTST's channel-independent design.
        patches = values.unfold(
            dimension=2,
            size=self.patch_length,
            step=self.patch_stride,
        )
        batch, feature, patch, _ = patches.shape
        tokens = self.patch_projection(patches)
        tokens = tokens.reshape(batch * feature, patch, -1)
        encoded = self.encoder(tokens + self.position)
        pooled = self.normalization(encoded.mean(dim=1))
        return pooled.reshape(batch, -1)

    def forward(self, values: Any) -> Any:
        return self.classifier(self.encode(values))


class PatchTSTLiteClassifier(TemporalConvClassifier):
    """Versioned PatchTST-lite research challenger.

    It reuses the same fold-local normalization, deterministic optimizer,
    balanced loss and sklearn probability interface as the causal TCN. All
    patches are drawn from the already-closed historical lookback and the
    exact-coverage validator forbids silently dropping either edge.
    """

    def __init__(
        self,
        *,
        sequence_length: int = 64,
        feature_count: int = 1,
        patch_length: int = 8,
        patch_stride: int = 4,
        d_model: int = 32,
        n_heads: int = 4,
        encoder_layers: int = 2,
        feedforward_multiplier: int = 2,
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
        super().__init__(
            sequence_length=sequence_length,
            feature_count=feature_count,
            hidden_channels=d_model,
            levels=1,
            kernel_size=2,
            dropout=dropout,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            class_weight=class_weight,
            pretrain_epochs=pretrain_epochs,
            pretrain_mask_ratio=pretrain_mask_ratio,
            auxiliary_loss_weight=auxiliary_loss_weight,
            device=device,
            num_threads=num_threads,
            seed=seed,
        )
        self.patch_length = patch_length
        self.patch_stride = patch_stride
        self.d_model = d_model
        self.n_heads = n_heads
        self.encoder_layers = encoder_layers
        self.feedforward_multiplier = feedforward_multiplier

    def _validate_hyperparameters(self) -> None:
        self._validate_common_hyperparameters()
        integer_ranges = {
            "patch_length": (self.patch_length, 2, 1_024),
            "patch_stride": (self.patch_stride, 1, 1_024),
            "d_model": (self.d_model, 4, 2_048),
            "n_heads": (self.n_heads, 1, 64),
            "encoder_layers": (self.encoder_layers, 1, 12),
            "feedforward_multiplier": (
                self.feedforward_multiplier,
                1,
                16,
            ),
        }
        for name, (value, minimum, maximum) in integer_ranges.items():
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or not minimum <= value <= maximum
            ):
                raise ValueError(f"PATCHTST_{name.upper()}_OUT_OF_RANGE")
        if self.patch_length > self.sequence_length:
            raise ValueError("PATCHTST_PATCH_LONGER_THAN_SEQUENCE")
        if (self.sequence_length - self.patch_length) % self.patch_stride != 0:
            raise ValueError("PATCHTST_PATCH_STRIDE_DOES_NOT_COVER_LOOKBACK")
        if self.d_model % self.n_heads != 0:
            raise ValueError("PATCHTST_D_MODEL_NOT_DIVISIBLE_BY_HEADS")
        if 1 + (
            (self.sequence_length - self.patch_length) // self.patch_stride
        ) < 2:
            raise ValueError("PATCHTST_REQUIRES_AT_LEAST_TWO_PATCHES")

    def _build_network(self, class_count: int) -> Any:
        return _PatchTSTLiteNetwork(
            sequence_length=self.sequence_length,
            feature_count=self.feature_count,
            class_count=class_count,
            patch_length=self.patch_length,
            patch_stride=self.patch_stride,
            d_model=self.d_model,
            n_heads=self.n_heads,
            encoder_layers=self.encoder_layers,
            feedforward_multiplier=self.feedforward_multiplier,
            dropout=float(self.dropout),
        )

    def _set_architecture_metadata(self) -> None:
        self.architecture_ = "PatchTSTLite"
        self.patch_count_ = 1 + (
            (self.sequence_length - self.patch_length) // self.patch_stride
        )
        self.receptive_field_ = self.sequence_length
