from __future__ import annotations

from typing import Any

import torch

from .sequence_classifier import TemporalConvClassifier


class _CausalDiagonalSSMBlock(torch.nn.Module):
    """Small, stable, strictly causal diagonal state-space block.

    This is a native PyTorch state-space layer, not an implementation of
    Mamba.  Each channel has a learned decay constrained to ``(0.5, 0.999)``;
    the recurrent scan can therefore use only the current and earlier closed
    observations while remaining numerically bounded on CPU.
    """

    def __init__(
        self,
        *,
        d_model: int,
        d_state: int,
        feedforward_multiplier: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.input_norm = torch.nn.LayerNorm(d_model)
        self.state_input = torch.nn.Linear(d_model, d_state)
        self.decay_logits = torch.nn.Parameter(torch.zeros(d_state))
        self.state_output = torch.nn.Linear(d_state, d_model)
        self.output_gate = torch.nn.Linear(d_model, d_model)
        self.direct_scale = torch.nn.Parameter(torch.ones(d_model))
        self.dropout = torch.nn.Dropout(dropout)
        self.feedforward_norm = torch.nn.LayerNorm(d_model)
        hidden = d_model * feedforward_multiplier
        self.feedforward = torch.nn.Sequential(
            torch.nn.Linear(d_model, hidden),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden, d_model),
        )

    def forward(self, values: Any) -> Any:
        # values: [batch, time, d_model].  The explicit left-to-right scan is
        # intentionally simple and portable across CPU-only Windows hosts.
        normalized = self.input_norm(values)
        drive = torch.tanh(self.state_input(normalized))
        decay = 0.5 + 0.499 * torch.sigmoid(self.decay_logits)
        injection = 1.0 - decay
        state = torch.zeros(
            values.shape[0],
            drive.shape[-1],
            dtype=values.dtype,
            device=values.device,
        )
        outputs: list[Any] = []
        for step in range(values.shape[1]):
            state = decay * state + injection * drive[:, step, :]
            outputs.append(state)
        states = torch.stack(outputs, dim=1)
        gated = self.state_output(states) * torch.sigmoid(
            self.output_gate(normalized)
        )
        mixed = gated + normalized * self.direct_scale
        values = values + self.dropout(mixed)
        values = values + self.dropout(
            self.feedforward(self.feedforward_norm(values))
        )
        return values


class _CausalStateSpaceNetwork(torch.nn.Module):
    def __init__(
        self,
        *,
        feature_count: int,
        class_count: int,
        d_model: int,
        d_state: int,
        layers: int,
        feedforward_multiplier: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.input_projection = torch.nn.Linear(feature_count, d_model)
        self.encoder = torch.nn.ModuleList(
            [
                _CausalDiagonalSSMBlock(
                    d_model=d_model,
                    d_state=d_state,
                    feedforward_multiplier=feedforward_multiplier,
                    dropout=dropout,
                )
                for _ in range(layers)
            ]
        )
        self.normalization = torch.nn.LayerNorm(d_model)
        self.classifier = torch.nn.Linear(d_model, class_count)
        self.representation_dim = d_model

    def encode(self, values: Any) -> Any:
        # The shared sequence estimator supplies [batch, feature, time].
        encoded = self.input_projection(values.transpose(1, 2))
        for block in self.encoder:
            encoded = block(encoded)
        return self.normalization(encoded[:, -1, :])

    def forward(self, values: Any) -> Any:
        return self.classifier(self.encode(values))


class CausalStateSpaceClassifier(TemporalConvClassifier):
    """Contract-compatible causal SSM research challenger.

    Fold-local normalization, deterministic fitting, sample weights, causal
    denoising and the fast-profit multi-task heads are inherited from the
    audited sequence estimator.  The model is always Research Shadow and has
    no order-execution authority.
    """

    research_only = True
    deployment_stage = "challenger_shadow"
    final_trade_decision = False

    def __init__(
        self,
        *,
        sequence_length: int = 64,
        feature_count: int = 1,
        d_model: int = 32,
        d_state: int = 32,
        layers: int = 2,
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
        self.d_model = d_model
        self.d_state = d_state
        self.layers = layers
        self.feedforward_multiplier = feedforward_multiplier

    def _validate_hyperparameters(self) -> None:
        self._validate_common_hyperparameters()
        integer_ranges = {
            "d_model": (self.d_model, 4, 2_048),
            "d_state": (self.d_state, 4, 2_048),
            "layers": (self.layers, 1, 12),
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
                raise ValueError(f"CAUSAL_SSM_{name.upper()}_OUT_OF_RANGE")

    def _build_network(self, class_count: int) -> Any:
        return _CausalStateSpaceNetwork(
            feature_count=self.feature_count,
            class_count=class_count,
            d_model=self.d_model,
            d_state=self.d_state,
            layers=self.layers,
            feedforward_multiplier=self.feedforward_multiplier,
            dropout=float(self.dropout),
        )

    def _set_architecture_metadata(self) -> None:
        self.architecture_ = "CausalDiagonalSSM"
        self.receptive_field_ = self.sequence_length
        self.state_dimension_ = self.d_state

