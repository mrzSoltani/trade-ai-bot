"""Tiny trainable causal candlestick vision encoder.

Torch is imported only by the fit function.  The portable current-state path
uses :func:`numpy_forward`, so a one-minute advisory inference never pays the
Torch import/start-up cost.  The encoder is deliberately small: 32 image
patches, one learned self-attention block, a raw-OHLCV residual branch and a
three-class head.  It is a research Shadow model, not an order authority.
"""

from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json
from math import sqrt
from typing import Any

import numpy as np


VISION_V2_INPUT_CONTRACT = "causal-candle-raster-tiny-vit-exact-first-passage-v2"
VISION_V2_ARTIFACT_CONTRACT = "vision-portable-tiny-vit-numpy-v2"
SHARP_EPISODE_CONTEXT_CONTRACT = "candlestick-vision-sharp-context-v1"
SHARP_EPISODE_CHECKSUM_CONTRACT = "vision-sharp-context-sha256-f64be-v1"
SHARP_EPISODE_DEFINITION = "causal-atr20-sharp-sequence-outcome-5m-v1"
SHARP_EPISODE_FEATURE_CONTRACT = "causal-sharp-event-features-at-decision-v1"
SHARP_EPISODE_PROOF_CONTRACT = "sharp-episode-classification-proof-v1"
SHARP_EPISODE_OUTCOMES = ("continuation", "reversal", "trap", "stalled")
SHARP_EPISODE_FEATURE_NAMES = (
    "eventActive",
    "direction",
    "consecutiveBarsDiv5",
    "aggregateBodyAtr",
    "aggregateRangeAtr",
    "aggregateVolumeRatio",
    "displacementAtr",
    "efficiency",
    "breakoutPrior20",
    "preTrendAtr",
    "preCompressionRatio",
)


def sharp_episode_proof_contract() -> dict[str, Any]:
    """Return the immutable semantic gate required before claiming proof."""
    return {
        "version": SHARP_EPISODE_PROOF_CONTRACT,
        "evaluationPartitions": ["validation", "locked_oos"],
        "minimumSamplesPerEvaluationPartition": 64,
        "minimumObservedClasses": 3,
        "balancedAccuracyThreshold": "max(0.30,1/observed_classes+0.05)",
        "positivePairedBlockBootstrapLowerBoundRequired": True,
        "baselineContract": "train-majority-class-balanced-accuracy-v1",
        "promotionAuthority": False,
    }


def _true_ranges(
    highs: np.ndarray, lows: np.ndarray, closes: np.ndarray,
) -> np.ndarray:
    previous = np.concatenate((closes[:1], closes[:-1]))
    return np.maximum.reduce((highs - lows, np.abs(highs - previous), np.abs(lows - previous)))


def _sharp_tail_descriptor(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    volumes: np.ndarray,
    *,
    require_first_crossing: bool,
) -> dict[str, float | int | bool | str] | None:
    """Describe a newly-triggered sharp tail using information available now.

    ATR, volume, trend and breakout references end strictly before the first
    event candle.  The trigger fires only on the first threshold crossing, so
    a three-bar impulse is not counted again after its qualifying two-bar
    prefix.  No outcome/future candle is inspected here.
    """
    o, h, l, c, v = [
        np.asarray(value, dtype=np.float64)
        for value in (opens, highs, lows, closes, volumes)
    ]
    if len({len(value) for value in (o, h, l, c, v)}) != 1 or len(c) < 23:
        return None
    if any(not np.all(np.isfinite(value)) for value in (o, h, l, c, v)):
        return None
    true_range = _true_ranges(h, l, c)
    candidate: dict[str, float | int | bool | str] | None = None
    for count in range(min(5, len(c) - 21), 1, -1):
        start = len(c) - count
        if start < 21:
            continue
        signed_bodies = c[start:] - o[start:]
        signs = np.sign(signed_bodies)
        if not (np.all(signs > 0) or np.all(signs < 0)):
            continue
        direction = 1.0 if signs[0] > 0 else -1.0
        reference_slice = slice(start - 20, start)
        reference_atr = float(np.mean(true_range[reference_slice]))
        reference_volume = float(np.median(v[reference_slice]))
        if reference_atr <= 1e-12 or reference_volume < 0:
            continue
        body_atr = np.abs(signed_bodies) / reference_atr
        aggregate_body = float(np.sum(np.abs(signed_bodies)) / reference_atr)
        aggregate_range = float(np.sum(h[start:] - l[start:]) / reference_atr)
        displacement = float(abs(c[-1] - o[start]) / reference_atr)
        efficiency = displacement / max(aggregate_range, 1e-12)
        if (
            np.any(body_atr < 0.35)
            or aggregate_body < 1.5
            or displacement < 1.25
            or efficiency < 0.55
        ):
            continue
        prior_high = float(np.max(h[reference_slice]))
        prior_low = float(np.min(l[reference_slice]))
        breakout = bool(c[-1] > prior_high) if direction > 0 else bool(c[-1] < prior_low)
        pre_trend = float((c[start - 1] - o[start - 20]) / reference_atr)
        pre_compression = float(
            np.mean(true_range[max(start - 5, 0):start]) / reference_atr
        )
        candidate = {
            "direction": "up" if direction > 0 else "down",
            "consecutiveBars": int(count),
            "referenceAtr": reference_atr,
            "referenceVolumeMedian": reference_volume,
            "aggregateBodyAtr": aggregate_body,
            "aggregateRangeAtr": aggregate_range,
            "aggregateVolumeRatio": float(np.mean(v[start:]) / max(reference_volume, 1e-12)),
            "displacementAtr": displacement,
            "efficiency": float(efficiency),
            "breakoutPrior20": breakout,
            "preTrendAtr": pre_trend,
            "preCompressionRatio": pre_compression,
            "eventStartIndex": int(start),
            "eventEndIndex": int(len(c) - 1),
        }
        break
    if candidate is None:
        return None
    if require_first_crossing and len(c) > 23:
        earlier = _sharp_tail_descriptor(
            o[:-1], h[:-1], l[:-1], c[:-1], v[:-1], require_first_crossing=False
        )
        if earlier is not None:
            return None
    return candidate


def sharp_episode_features(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    volumes: np.ndarray,
) -> tuple[np.ndarray, dict[str, float | int | bool | str] | None]:
    """Return fixed-width current inputs and a named causal explanation."""
    descriptor = _sharp_tail_descriptor(
        opens, highs, lows, closes, volumes, require_first_crossing=True
    )
    if descriptor is None:
        return np.zeros(len(SHARP_EPISODE_FEATURE_NAMES), dtype=np.float64), None
    direction = 1.0 if descriptor["direction"] == "up" else -1.0
    features = np.asarray(
        [
            1.0,
            direction,
            float(descriptor["consecutiveBars"]) / 5.0,
            float(descriptor["aggregateBodyAtr"]),
            float(descriptor["aggregateRangeAtr"]),
            float(descriptor["aggregateVolumeRatio"]),
            float(descriptor["displacementAtr"]),
            float(descriptor["efficiency"]),
            float(bool(descriptor["breakoutPrior20"])),
            float(descriptor["preTrendAtr"]),
            float(descriptor["preCompressionRatio"]),
        ],
        dtype=np.float64,
    )
    return np.clip(features, -20.0, 20.0), descriptor


def sharp_episode_outcome(
    descriptor: dict[str, float | int | bool | str],
    event_close: float,
    future_highs: np.ndarray,
    future_lows: np.ndarray,
    future_closes: np.ndarray,
) -> dict[str, float | str]:
    """Label five fully closed post-decision bars; never used as an input."""
    high = np.asarray(future_highs, dtype=np.float64)
    low = np.asarray(future_lows, dtype=np.float64)
    close = np.asarray(future_closes, dtype=np.float64)
    if len(high) != 5 or len(low) != 5 or len(close) != 5:
        raise ValueError("VISION_SHARP_EPISODE_OUTCOME_HORIZON_INVALID")
    atr = float(descriptor["referenceAtr"])
    if atr <= 0 or any(not np.all(np.isfinite(value)) for value in (high, low, close)):
        raise ValueError("VISION_SHARP_EPISODE_OUTCOME_VALUES_INVALID")
    direction = 1.0 if descriptor["direction"] == "up" else -1.0
    favorable = (
        (high - event_close) / atr if direction > 0 else (event_close - low) / atr
    )
    adverse = (
        (event_close - low) / atr if direction > 0 else (high - event_close) / atr
    )
    first_passage = "neither"
    for fav, adv in zip(favorable, adverse):
        reached_favorable = bool(fav >= 0.75)
        reached_adverse = bool(adv >= 0.75)
        if reached_favorable and reached_adverse:
            first_passage = "ambiguous"
            break
        if reached_favorable:
            first_passage = "continuation"
            break
        if reached_adverse:
            first_passage = "reversal"
            break
    close_displacement = float(direction * (close[-1] - event_close) / atr)
    if first_passage == "reversal" and bool(descriptor["breakoutPrior20"]):
        outcome = "trap"
    elif first_passage == "continuation":
        outcome = "continuation"
    elif first_passage == "reversal":
        outcome = "reversal"
    else:
        outcome = "stalled"
    return {
        "outcome": outcome,
        "favorableExcursionAtr": float(max(0.0, np.max(favorable))),
        "adverseExcursionAtr": float(max(0.0, np.max(adverse))),
        "closeDisplacementAtr": close_displacement,
        "firstPassage": first_passage,
    }


def _patches(images: np.ndarray) -> np.ndarray:
    values = np.asarray(images, dtype=np.float32)
    if values.ndim != 4 or values.shape[1:] != (3, 32, 64):
        raise ValueError("VISION_V2_IMAGE_SHAPE_INVALID")
    # B,C,H,W -> B,(4*8),(C*8*8)
    return (
        values.reshape(len(values), 3, 4, 8, 8, 8)
        .transpose(0, 2, 4, 1, 3, 5)
        .reshape(len(values), 32, 192)
    )


def _softmax(values: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = values - np.max(values, axis=axis, keepdims=True)
    result = np.exp(np.clip(shifted, -40.0, 40.0))
    return result / np.maximum(result.sum(axis=axis, keepdims=True), 1e-12)


def _layer_norm(values: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    mean = values.mean(axis=-1, keepdims=True)
    variance = ((values - mean) ** 2).mean(axis=-1, keepdims=True)
    return (values - mean) / np.sqrt(variance + 1e-5) * weight + bias


def _numpy_encoded(
    images: np.ndarray,
    raw_features: np.ndarray,
    artifact: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    weights = artifact.get("weights")
    if not isinstance(weights, dict):
        raise ValueError("VISION_V2_WEIGHTS_MISSING")
    arrays = {key: np.asarray(value, dtype=np.float64) for key, value in weights.items()}
    raw = np.asarray(raw_features, dtype=np.float64)
    if raw.ndim == 1:
        raw = raw[None, :]
    patches = _patches(images).astype(np.float64)
    tokens = patches @ arrays["patch_w"] + arrays["patch_b"] + arrays["position"]
    q = tokens @ arrays["q_w"]
    k = tokens @ arrays["k_w"]
    v = tokens @ arrays["v_w"]
    attention = _softmax(q @ np.swapaxes(k, 1, 2) / sqrt(tokens.shape[-1]))
    attended = attention @ v @ arrays["o_w"]
    encoded = _layer_norm(tokens + attended, arrays["norm1_w"], arrays["norm1_b"])
    feed = np.maximum(0.0, encoded @ arrays["ff1_w"] + arrays["ff1_b"])
    feed = feed @ arrays["ff2_w"] + arrays["ff2_b"]
    encoded = _layer_norm(encoded + feed, arrays["norm2_w"], arrays["norm2_b"])
    pooled = encoded.mean(axis=1)
    raw_scaled = (raw - arrays["raw_mean"]) / np.maximum(arrays["raw_scale"], 1e-6)
    hidden = np.tanh(
        np.concatenate((pooled, raw_scaled), axis=1) @ arrays["head1_w"]
        + arrays["head1_b"]
    )
    # Average attention received by every patch.  This is an explanation of
    # this fitted encoder, not causal proof that a named pattern creates PnL.
    importance = attention.mean(axis=1)
    importance /= np.maximum(importance.sum(axis=1, keepdims=True), 1e-12)
    return hidden, importance, arrays


def numpy_forward(
    images: np.ndarray,
    raw_features: np.ndarray,
    artifact: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Return direction probabilities and patch importance using portable weights."""
    hidden, importance, arrays = _numpy_encoded(images, raw_features, artifact)
    logits = hidden @ arrays["head2_w"] + arrays["head2_b"]
    return _softmax(logits), importance


def numpy_sharp_episode_forward(
    images: np.ndarray,
    raw_features: np.ndarray,
    artifact: dict[str, Any],
) -> np.ndarray | None:
    """Run the optional portable continuation/reversal/trap/stalled head."""
    weights = artifact.get("weights")
    if not isinstance(weights, dict) or not {"sharp_head_w", "sharp_head_b"} <= set(weights):
        return None
    hidden, _, arrays = _numpy_encoded(images, raw_features, artifact)
    logits = hidden @ arrays["sharp_head_w"] + arrays["sharp_head_b"]
    probabilities = _softmax(logits)
    if probabilities.shape[1] != len(SHARP_EPISODE_OUTCOMES):
        raise ValueError("VISION_SHARP_EPISODE_HEAD_SHAPE_INVALID")
    return probabilities


def portable_checksum(payload: dict[str, Any]) -> str:
    return sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _economic_returns(
    probabilities: np.ndarray,
    long_returns: np.ndarray,
    short_returns: np.ndarray,
    costs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    actions = np.argmax(probabilities, axis=1) - 1
    gross = np.where(actions > 0, long_returns, np.where(actions < 0, short_returns, 0.0))
    return actions, gross - (actions != 0).astype(np.float64) * costs


def train_tiny_vit(
    images: np.ndarray,
    raw_features: np.ndarray,
    labels: np.ndarray,
    long_returns: np.ndarray,
    short_returns: np.ndarray,
    costs: np.ndarray,
    train_indices: np.ndarray,
    validation_indices: np.ndarray,
    *,
    seed: int,
    epochs: int = 18,
    sharp_episode_targets: np.ndarray | None = None,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, dict[str, Any]]:
    """Fit the actual patch/attention weights and select on validation economics."""
    import os

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    import torch
    from torch import nn

    torch.set_num_threads(1)
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    patch_values = _patches(images)
    raw_values = np.asarray(raw_features, dtype=np.float32)
    label_values = np.asarray(labels, dtype=np.int64) + 1
    raw_mean = raw_values[train_indices].mean(axis=0)
    raw_scale = raw_values[train_indices].std(axis=0)
    raw_scale = np.where(raw_scale > 1e-6, raw_scale, 1.0).astype(np.float32)
    sharp_values = (
        np.full(len(label_values), -1, dtype=np.int64)
        if sharp_episode_targets is None
        else np.asarray(sharp_episode_targets, dtype=np.int64)
    )
    if sharp_values.shape != label_values.shape or np.any((sharp_values < -1) | (sharp_values >= 4)):
        raise ValueError("VISION_SHARP_EPISODE_TARGETS_INVALID")
    sharp_train = sharp_values[train_indices]
    sharp_counts = np.bincount(sharp_train[sharp_train >= 0], minlength=4)
    sharp_enabled = bool(np.sum(sharp_counts) >= 24 and np.count_nonzero(sharp_counts) >= 2)

    class TinyVision(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            width = 16
            self.patch = nn.Linear(192, width)
            self.position = nn.Parameter(torch.zeros(32, width))
            self.q = nn.Linear(width, width, bias=False)
            self.k = nn.Linear(width, width, bias=False)
            self.v = nn.Linear(width, width, bias=False)
            self.o = nn.Linear(width, width, bias=False)
            self.norm1 = nn.LayerNorm(width)
            self.ff1 = nn.Linear(width, 32)
            self.ff2 = nn.Linear(32, width)
            self.norm2 = nn.LayerNorm(width)
            self.head1 = nn.Linear(width + raw_values.shape[1], 24)
            self.head2 = nn.Linear(24, 3)
            self.sharp_head = nn.Linear(24, 4) if sharp_enabled else None

        def forward(self, patch_x: Any, raw_x: Any) -> Any:
            token = self.patch(patch_x) + self.position
            q, k, v = self.q(token), self.k(token), self.v(token)
            attention = torch.softmax(q @ k.transpose(1, 2) / sqrt(token.shape[-1]), dim=-1)
            encoded = self.norm1(token + self.o(attention @ v))
            encoded = self.norm2(encoded + self.ff2(torch.relu(self.ff1(encoded))))
            raw_scaled = (raw_x - torch.as_tensor(raw_mean)) / torch.as_tensor(raw_scale)
            hidden = torch.tanh(self.head1(torch.cat((encoded.mean(dim=1), raw_scaled), dim=1)))
            return self.head2(hidden), None if self.sharp_head is None else self.sharp_head(hidden)

    model = TinyVision()
    initial_patch_weight = model.patch.weight.detach().cpu().numpy().copy()
    counts = np.bincount(label_values[train_indices], minlength=3).astype(np.float64)
    class_weight = np.sqrt(max(float(counts.max()), 1.0) / np.maximum(counts, 1.0))
    class_weight /= max(float(class_weight.mean()), 1e-12)
    loss_fn = nn.CrossEntropyLoss(weight=torch.as_tensor(class_weight, dtype=torch.float32))
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
    train_order = np.asarray(train_indices, dtype=np.int64)
    best_state = deepcopy(model.state_dict())
    best_score: float | None = None
    trace: list[dict[str, float | int | None]] = []
    for epoch in range(max(4, min(48, int(epochs)))):
        rng = np.random.default_rng(seed + epoch)
        shuffled = train_order.copy()
        rng.shuffle(shuffled)
        model.train()
        losses: list[float] = []
        for start in range(0, len(shuffled), 128):
            selected = shuffled[start : start + 128]
            logits, sharp_logits = model(
                torch.as_tensor(patch_values[selected]),
                torch.as_tensor(raw_values[selected]),
            )
            loss = loss_fn(logits, torch.as_tensor(label_values[selected]))
            selected_sharp = sharp_values[selected]
            sharp_mask = selected_sharp >= 0
            if sharp_logits is not None and np.any(sharp_mask):
                sharp_loss = nn.functional.cross_entropy(
                    sharp_logits[torch.as_tensor(sharp_mask)],
                    torch.as_tensor(selected_sharp[sharp_mask]),
                )
                loss = loss + 0.35 * sharp_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            numeric_loss = float(loss.detach())
            if not np.isfinite(numeric_loss):
                raise ValueError("VISION_TRAINING_LOSS_NON_FINITE")
            losses.append(numeric_loss)
        model.eval()
        with torch.no_grad():
            validation_probabilities = torch.softmax(
                model(
                    torch.as_tensor(patch_values[validation_indices]),
                    torch.as_tensor(raw_values[validation_indices]),
                )[0], dim=1,
            ).cpu().numpy()
        actions, returns = _economic_returns(
            validation_probabilities,
            long_returns[validation_indices],
            short_returns[validation_indices],
            costs[validation_indices],
        )
        active = int(np.count_nonzero(actions))
        score = float(np.sum(returns)) if active >= 24 else None
        trace.append({
            "epoch": epoch + 1,
            "loss": float(np.mean(losses)),
            "validationNetReturn": score,
            "validationActivePredictions": active,
        })
        if score is not None and (best_score is None or score > best_score):
            best_score = score
            best_state = deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    model.eval()

    state = model.state_dict()
    portable = {
        "patch_w": state["patch.weight"].cpu().numpy().T.tolist(),
        "patch_b": state["patch.bias"].cpu().numpy().tolist(),
        "position": state["position"].cpu().numpy().tolist(),
        "q_w": state["q.weight"].cpu().numpy().T.tolist(),
        "k_w": state["k.weight"].cpu().numpy().T.tolist(),
        "v_w": state["v.weight"].cpu().numpy().T.tolist(),
        "o_w": state["o.weight"].cpu().numpy().T.tolist(),
        "norm1_w": state["norm1.weight"].cpu().numpy().tolist(),
        "norm1_b": state["norm1.bias"].cpu().numpy().tolist(),
        "ff1_w": state["ff1.weight"].cpu().numpy().T.tolist(),
        "ff1_b": state["ff1.bias"].cpu().numpy().tolist(),
        "ff2_w": state["ff2.weight"].cpu().numpy().T.tolist(),
        "ff2_b": state["ff2.bias"].cpu().numpy().tolist(),
        "norm2_w": state["norm2.weight"].cpu().numpy().tolist(),
        "norm2_b": state["norm2.bias"].cpu().numpy().tolist(),
        "head1_w": state["head1.weight"].cpu().numpy().T.tolist(),
        "head1_b": state["head1.bias"].cpu().numpy().tolist(),
        "head2_w": state["head2.weight"].cpu().numpy().T.tolist(),
        "head2_b": state["head2.bias"].cpu().numpy().tolist(),
        "raw_mean": raw_mean.tolist(),
        "raw_scale": raw_scale.tolist(),
    }
    if sharp_enabled:
        portable["sharp_head_w"] = state["sharp_head.weight"].cpu().numpy().T.tolist()
        portable["sharp_head_b"] = state["sharp_head.bias"].cpu().numpy().tolist()
    all_probabilities, all_attention = numpy_forward(images, raw_features, {"weights": portable})
    if not np.all(np.isfinite(all_probabilities)) or not np.all(np.isfinite(all_attention)):
        raise ValueError("VISION_TRAINING_OUTPUT_NON_FINITE")
    return portable, all_probabilities, all_attention, {
        "epochs": len(trace),
        "bestValidationNetReturn": best_score,
        "validationSelectionAvailable": best_score is not None,
        "trace": trace,
        "trainableParameterCount": int(sum(parameter.numel() for parameter in model.parameters())),
        "patchProjectionUpdated": not np.allclose(
            state["patch.weight"].cpu().numpy(),
            initial_patch_weight,
        ),
        "sharpEpisodeHead": {
            "contractVersion": SHARP_EPISODE_CONTEXT_CONTRACT,
            "trained": sharp_enabled,
            "targetOnlyOutcomeFields": True,
            "trainSamples": int(np.sum(sharp_counts)),
            "trainClassCounts": {
                label: int(sharp_counts[index])
                for index, label in enumerate(SHARP_EPISODE_OUTCOMES)
            },
        },
    }


def named_candlestick_patterns(
    opens: np.ndarray, highs: np.ndarray, lows: np.ndarray, closes: np.ndarray,
) -> dict[str, float]:
    """Deterministic causal pattern descriptors for explanation only."""
    o, h, l, c = [np.asarray(value, dtype=np.float64) for value in (opens, highs, lows, closes)]
    if min(len(o), len(h), len(l), len(c)) < 3:
        return {}
    span = np.maximum(h - l, np.maximum(np.abs(c) * 1e-9, 1e-12))
    body = np.abs(c - o)
    upper = h - np.maximum(o, c)
    lower = np.minimum(o, c) - l
    bullish = c > o
    previous_body_low = min(o[-2], c[-2])
    previous_body_high = max(o[-2], c[-2])
    current_body_low = min(o[-1], c[-1])
    current_body_high = max(o[-1], c[-1])
    recent_range = float(np.mean(span[-6:-1])) if len(span) >= 6 else float(np.mean(span[:-1]))
    prior_high = float(np.max(h[-21:-1])) if len(h) >= 21 else float(np.max(h[:-1]))
    prior_low = float(np.min(l[-21:-1])) if len(l) >= 21 else float(np.min(l[:-1]))
    return {
        "doji": float(body[-1] / span[-1] <= 0.1),
        "hammer": float(lower[-1] >= 2 * max(body[-1], span[-1] * 0.05) and upper[-1] <= body[-1]),
        "shootingStar": float(upper[-1] >= 2 * max(body[-1], span[-1] * 0.05) and lower[-1] <= body[-1]),
        "bullishEngulfing": float(bullish[-1] and not bullish[-2] and current_body_low <= previous_body_low and current_body_high >= previous_body_high),
        "bearishEngulfing": float(not bullish[-1] and bullish[-2] and current_body_low <= previous_body_low and current_body_high >= previous_body_high),
        "insideBar": float(h[-1] <= h[-2] and l[-1] >= l[-2]),
        "outsideBar": float(h[-1] >= h[-2] and l[-1] <= l[-2]),
        "compression": float(span[-1] <= max(recent_range * 0.65, 1e-12)),
        "bullishBreakout": float(c[-1] > prior_high),
        "bearishBreakout": float(c[-1] < prior_low),
    }
