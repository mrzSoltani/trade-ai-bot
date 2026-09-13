"""Fail-closed current-state inference for fitted specialist artifacts.

Training remains the slow six-hour research job.  This module only evaluates
the last fully closed, contiguous M1 state with the exact coefficients emitted
by that job.  Artifacts are JSON numeric payloads with SHA-256 checksums; no
pickle, dynamic import or executable model payload is accepted.
"""

from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
import json
from typing import Any

import numpy as np

from .causal_specialists import (
    GNN_INPUT_CONTRACT,
    GNN_PORTABLE_ARTIFACT_CONTRACT,
    VISION_INPUT_CONTRACT,
    VISION_PORTABLE_ARTIFACT_CONTRACT,
    _baseline_candle_features,
    _base,
    _canonical_hash,
    _model_hash,
    _patch_attention,
    _probabilities,
    _render_candles,
    _sgc_features,
    _valid_ohlcv_window,
    _valid_price_series,
)
from .diffusion_scenario import (
    DIFFUSION_CONTRACT,
    PORTABLE_ARTIFACT_CONTRACT,
    _conditioning,
    _parse_timestamp,
    _time_features,
)
from .vision_transformer import (
    SHARP_EPISODE_CONTEXT_CONTRACT,
    SHARP_EPISODE_DEFINITION,
    SHARP_EPISODE_FEATURE_CONTRACT,
    SHARP_EPISODE_FEATURE_NAMES,
    SHARP_EPISODE_OUTCOMES,
    VISION_V2_ARTIFACT_CONTRACT,
    VISION_V2_INPUT_CONTRACT,
    named_candlestick_patterns,
    numpy_forward as vision_numpy_forward,
    numpy_sharp_episode_forward,
    portable_checksum as vision_portable_checksum,
    sharp_episode_proof_contract,
    sharp_episode_features,
)


BUNDLE_CONTRACT = "specialist-stable-inference-bundle-v1"
INFERENCE_CONTRACT = "specialist-portable-artifact-current-m1-v1"
LABEL_CONTRACT = "cost_adjusted_first_passage_next_open_min_2R_net_1R_net_v3"
FEEDBACK_CONTRACT = "cost_adjusted_first_passage_feedback_v1"
FILL_POLICY = "next_m1_open_after_decision_v1"
COST_MODEL = "spread_plus_max_25pct_spread_3pct_risk_v1"
SUPPORTED = {"diffusion_scenarios", "cross_asset_gnn", "candlestick_vision"}


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _blocked(
    algorithm: str,
    symbol: str,
    reason: str,
    source: dict[str, Any] | None = None,
) -> dict[str, Any]:
    selected = algorithm if algorithm in SUPPORTED else "diffusion_scenarios"
    result = _base(selected, "blocked", [reason])
    result.update(
        {
            "symbol": symbol or None,
            "timeframe": "M1",
            "horizon": "5m",
            "modelVersion": (source or {}).get("modelVersion"),
            "modelType": (source or {}).get("modelType"),
            "stableInferenceContractVersion": INFERENCE_CONTRACT,
        }
    )
    return result


def _artifact_checksum_valid(artifact: dict[str, Any]) -> bool:
    checksum = artifact.get("artifactChecksum")
    payload = {key: value for key, value in artifact.items() if key != "artifactChecksum"}
    return (
        isinstance(checksum, str)
        and len(checksum) == 64
        and _canonical_hash(payload) == checksum
    )


def _decision_contract(
    contracts: dict[str, Any], symbol: str, timestamp: str
) -> dict[str, Any] | None:
    raw = contracts.get(symbol)
    if not isinstance(raw, dict):
        return None
    cost = _finite(raw.get("transactionCost"))
    risk = _finite(raw.get("riskDistance"))
    target = _finite(raw.get("targetDistance"))
    minimum_rr = _finite(raw.get("minimumRiskReward"))
    if (
        str(raw.get("symbol") or "").strip().upper() != symbol
        or raw.get("timeframe") != "M1"
        or raw.get("timestamp") != timestamp
        or int(raw.get("horizonMinutes") or 0) != 5
        or raw.get("labelContractVersion") != LABEL_CONTRACT
        or raw.get("feedbackContractVersion") != FEEDBACK_CONTRACT
        or raw.get("fillPolicy") != FILL_POLICY
        or raw.get("costModelVersion") != COST_MODEL
        or cost is None
        or cost < 0
        or risk is None
        or risk <= 0
        or target is None
        or target <= 0
        or minimum_rr is None
        or minimum_rr < 2
    ):
        return None
    return raw


def _fresh(latest_ms: int, now_value: Any, maximum_age_seconds: int) -> bool:
    if not isinstance(now_value, str):
        return False
    try:
        now = datetime.fromisoformat(now_value.replace("Z", "+00:00"))
    except ValueError:
        return False
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    age_ms = int(now.timestamp() * 1_000) - latest_ms
    return -5_000 <= age_ms <= maximum_age_seconds * 1_000


def _iso(milliseconds: int) -> str:
    return datetime.fromtimestamp(
        milliseconds / 1_000, tz=timezone.utc
    ).isoformat().replace("+00:00", "Z")


def _base_prediction(
    source: dict[str, Any],
    *,
    timestamp: str,
    probabilities: dict[str, float],
    expected_return: float,
    cost: float,
) -> dict[str, Any]:
    algorithm = str(source.get("algorithm") or "")
    result = _base(algorithm, "predicted", [])
    result.update(
        {
            "symbol": str(source.get("symbol") or "").strip().upper(),
            "timeframe": "M1",
            "horizon": "5m",
            "timestamp": timestamp,
            "modelType": source.get("modelType"),
            "modelVersion": source.get("modelVersion"),
            "architecture": source.get("architecture"),
            "inputContract": source.get("inputContract"),
            "artifactLineage": {
                **(
                    source.get("artifactLineage")
                    if isinstance(source.get("artifactLineage"), dict)
                    else {}
                ),
                "stableInferenceContractVersion": INFERENCE_CONTRACT,
            },
            "trainingEvidence": {
                "stableArtifactInference": True,
                "fitOrSelectionPerformed": False,
                "portableArtifactContractVersion": (
                    source.get("portableArtifact") or {}
                ).get("contractVersion"),
            },
            "prediction": int(max(probabilities, key=probabilities.get)),
            "probabilities": probabilities,
            "confidence": float(max(probabilities.values())),
            "expectedReturn": expected_return,
            "transactionCostReturn": cost,
            "stableInferenceContractVersion": INFERENCE_CONTRACT,
        }
    )
    return result


def _seed(model_version: str, latest_ms: int, base_seed: int) -> int:
    digest = sha256(f"{model_version}|{latest_ms}".encode()).digest()
    return (base_seed + int.from_bytes(digest[:4], "big")) % (2**32 - 1)


def _latest_diffusion_state(
    asset: dict[str, Any], context: int
) -> tuple[np.ndarray, float, int] | None:
    """Build only the current causal state; never recreate fit/label samples."""
    timestamps = list(asset.get("timestamps") or [])
    closes = list(asset.get("closes") or [])
    if len(timestamps) != len(closes) or len(closes) < context + 1:
        return None
    parsed = [_parse_timestamp(value) for value in timestamps]
    try:
        prices = np.asarray(closes, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if (
        any(value is None for value in parsed)
        or not np.all(np.isfinite(prices))
        or np.any(prices <= 0)
    ):
        return None
    times = np.asarray(parsed, dtype=np.int64)
    if np.any(np.diff(times) <= 0) or not np.all(np.diff(times)[-context:] == 60_000):
        return None
    current = np.diff(np.log(prices))[-context:]
    center = float(np.median(current))
    mad = float(np.median(np.abs(current - center))) * 1.4826
    standard = float(np.std(current))
    scale = max(mad, standard * 0.35, 1e-7)
    normalized = np.clip((current - center) / scale, -10.0, 10.0)
    return normalized, scale, int(times[-1] + 60_000)


def _infer_diffusion(
    source: dict[str, Any], asset: dict[str, Any], contracts: dict[str, Any],
    now_value: Any, maximum_age_seconds: int,
) -> dict[str, Any]:
    symbol = str(source.get("symbol") or "").strip().upper()
    artifact = source.get("portableArtifact")
    if not isinstance(artifact, dict) or not _artifact_checksum_valid(artifact):
        return _blocked("diffusion_scenarios", symbol, "DIFFUSION_PORTABLE_ARTIFACT_INVALID", source)
    context = int(artifact.get("contextLength") or 0)
    horizon = int(artifact.get("horizon") or 0)
    steps = int(artifact.get("steps") or 0)
    if (
        artifact.get("contractVersion") != PORTABLE_ARTIFACT_CONTRACT
        or artifact.get("algorithm") != "diffusion_scenarios"
        or artifact.get("modelVersion") != source.get("modelVersion")
        or str(artifact.get("symbol") or "").upper() != symbol
        or not 32 <= context <= 256
        or horizon != 5
        or not 4 <= steps <= 24
    ):
        return _blocked("diffusion_scenarios", symbol, "DIFFUSION_PORTABLE_ARTIFACT_CONTRACT_MISMATCH", source)
    current_state = _latest_diffusion_state(asset, context)
    if current_state is None:
        return _blocked("diffusion_scenarios", symbol, "DIFFUSION_CURRENT_CONTIGUOUS_STATE_UNAVAILABLE", source)
    latest_context, latest_scale, latest_decision_ms = current_state
    timestamp = _iso(latest_decision_ms)
    contract = _decision_contract(contracts, symbol, timestamp)
    if contract is None or not _fresh(latest_decision_ms, now_value, maximum_age_seconds):
        return _blocked("diffusion_scenarios", symbol, "DIFFUSION_CURRENT_DECISION_CONTRACT_OR_FRESHNESS_INVALID", source)
    betas = np.asarray(artifact.get("betas"), dtype=np.float64)
    denoisers = artifact.get("denoisers")
    condition_width = min(32, context) + 5
    feature_width = horizon + condition_width + 3
    if (
        betas.shape != (steps,)
        or not np.all(np.isfinite(betas))
        or np.any(betas <= 0)
        or np.any(betas >= 1)
        or not isinstance(denoisers, list)
        or len(denoisers) != steps
    ):
        return _blocked("diffusion_scenarios", symbol, "DIFFUSION_PORTABLE_NUMERIC_SHAPE_INVALID", source)
    coefficients: list[np.ndarray] = []
    intercepts: list[np.ndarray] = []
    for denoiser in denoisers:
        if not isinstance(denoiser, dict):
            return _blocked("diffusion_scenarios", symbol, "DIFFUSION_PORTABLE_NUMERIC_SHAPE_INVALID", source)
        coefficient = np.asarray(denoiser.get("coefficient"), dtype=np.float64)
        intercept = np.asarray(denoiser.get("intercept"), dtype=np.float64)
        if (
            coefficient.shape != (horizon, feature_width)
            or intercept.shape != (horizon,)
            or not np.all(np.isfinite(coefficient))
            or not np.all(np.isfinite(intercept))
        ):
            return _blocked("diffusion_scenarios", symbol, "DIFFUSION_PORTABLE_NUMERIC_SHAPE_INVALID", source)
        coefficients.append(coefficient)
        intercepts.append(intercept)
    scenario_count = max(32, min(512, int(artifact.get("scenarioCount") or 96)))
    random = np.random.default_rng(
        _seed(str(source.get("modelVersion") or ""), latest_decision_ms, int(artifact.get("seed") or 42))
    )
    current = random.standard_normal((scenario_count, horizon))
    condition = _conditioning(
        np.repeat(latest_context[None, :], scenario_count, axis=0)
    )
    alphas = 1.0 - betas
    alpha_bars = np.cumprod(alphas)
    for step in range(steps - 1, -1, -1):
        design = np.column_stack(
            (current, condition, _time_features(step, steps, scenario_count))
        )
        predicted_noise = design @ coefficients[step].T + intercepts[step]
        mean = (
            current
            - betas[step] / np.sqrt(max(1.0 - alpha_bars[step], 1e-12))
            * predicted_noise
        ) / np.sqrt(alphas[step])
        current = (
            mean + np.sqrt(betas[step]) * random.standard_normal(current.shape)
            if step > 0 else mean
        )
        current = np.clip(current, -20.0, 20.0)
    cumulative = (current * latest_scale).sum(axis=1)
    cost = float(contract["transactionCost"])
    up = float(np.mean(cumulative > cost))
    down = float(np.mean(cumulative < -cost))
    mass = np.asarray([down, max(0.0, 1.0 - up - down), up], dtype=np.float64)
    mass /= max(float(mass.sum()), 1e-12)
    probabilities = {"-1": float(mass[0]), "0": float(mass[1]), "1": float(mass[2])}
    result = _base_prediction(
        source,
        timestamp=timestamp,
        probabilities=probabilities,
        expected_return=float(np.median(cumulative)),
        cost=cost,
    )
    result["scenarioDistribution"] = {
        "scenarioCount": scenario_count,
        "transactionCostReturn": cost,
        "medianCumulativeReturn": float(np.median(cumulative)),
        "inferenceOnly": True,
    }
    return result


def _latest_gnn_features(
    assets: dict[str, dict[str, Any]], symbols: list[str], context: int
) -> tuple[np.ndarray, int] | None:
    parsed: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for symbol in symbols:
        value = _valid_price_series(assets.get(symbol) or {})
        if value is None:
            return None
        parsed[symbol] = value
    maps = {
        symbol: {int(at): float(price) for at, price in zip(times, prices)}
        for symbol, (times, prices) in parsed.items()
    }
    common_times = sorted(set.intersection(*(set(values) for values in maps.values())))
    if len(common_times) < context + 1:
        return None
    times = np.asarray(common_times, dtype=np.int64)
    prices = np.asarray(
        [[maps[symbol][int(at)] for at in times] for symbol in symbols],
        dtype=np.float64,
    )
    exact = np.diff(times) == 60_000
    if not np.all(exact[-context:]):
        return None
    returns = np.diff(np.log(prices), axis=1)
    history = returns[:, -context:]
    scale = np.maximum(np.std(history, axis=1, keepdims=True), 1e-7)
    normalized = np.clip(history / scale, -12.0, 12.0)
    features = np.column_stack(
        (
            normalized[:, -min(16, context):],
            normalized.mean(axis=1),
            normalized.std(axis=1),
            normalized[:, -1],
            normalized[:, -min(5, context):].mean(axis=1),
            np.max(normalized, axis=1),
            np.min(normalized, axis=1),
        )
    )
    return features, int(times[-1] + 60_000)


def _infer_gnn(
    source: dict[str, Any], assets: dict[str, dict[str, Any]], contracts: dict[str, Any],
    now_value: Any, maximum_age_seconds: int,
) -> dict[str, Any]:
    symbol = str(source.get("symbol") or "").strip().upper()
    artifact = source.get("portableArtifact")
    if not isinstance(artifact, dict) or not _artifact_checksum_valid(artifact):
        return _blocked("cross_asset_gnn", symbol, "GNN_PORTABLE_ARTIFACT_INVALID", source)
    symbols = [str(value).strip().upper() for value in artifact.get("symbols") or []]
    context = int(artifact.get("contextLength") or 0)
    horizon = int(artifact.get("horizon") or 0)
    target_index = int(artifact.get("targetIndex") or 0)
    alpha = _finite(artifact.get("alpha"))
    if (
        artifact.get("contractVersion") != GNN_PORTABLE_ARTIFACT_CONTRACT
        or artifact.get("algorithm") != "cross_asset_gnn"
        or artifact.get("modelVersion") != source.get("modelVersion")
        or str(artifact.get("symbol") or "").upper() != symbol
        or symbols != sorted(set(symbols))
        or len(symbols) < 3
        or symbol not in symbols
        or target_index != symbols.index(symbol)
        or not 16 <= context <= 128
        or horizon != 5
        or alpha is None
    ):
        return _blocked("cross_asset_gnn", symbol, "GNN_PORTABLE_ARTIFACT_CONTRACT_MISMATCH", source)
    latest = _latest_gnn_features(assets, symbols, context)
    if latest is None:
        return _blocked("cross_asset_gnn", symbol, "GNN_CURRENT_SYNCHRONIZED_STATE_UNAVAILABLE", source)
    node_features, latest_ms = latest
    timestamp = _iso(latest_ms)
    contract = _decision_contract(contracts, symbol, timestamp)
    if contract is None or not _fresh(latest_ms, now_value, maximum_age_seconds):
        return _blocked("cross_asset_gnn", symbol, "GNN_CURRENT_DECISION_CONTRACT_OR_FRESHNESS_INVALID", source)
    adjacency = np.asarray(artifact.get("adjacency"), dtype=np.float64)
    coefficient = np.asarray(artifact.get("coefficient"), dtype=np.float64)
    intercept = _finite(artifact.get("intercept"))
    sigma = _finite(artifact.get("residualSigma"))
    expected_checksum = str(artifact.get("modelChecksum") or "")
    computed_checksum = _model_hash(
        adjacency,
        coefficient,
        np.asarray([intercept if intercept is not None else np.nan]),
        contract=GNN_INPUT_CONTRACT,
        parameters={
            "symbols": symbols,
            "target": symbol,
            "context": context,
            "horizon": horizon,
            "alpha": alpha,
        },
    )
    if (
        adjacency.shape != (len(symbols), len(symbols))
        or coefficient.ndim != 1
        or intercept is None
        or sigma is None
        or sigma < 0
        or not np.all(np.isfinite(adjacency))
        or not np.all(np.isfinite(coefficient))
        or computed_checksum != expected_checksum
        or str(source.get("modelVersion") or "") != f"cross-asset-sgc-v1-{computed_checksum[:16]}"
    ):
        return _blocked("cross_asset_gnn", symbol, "GNN_PORTABLE_MODEL_CHECKSUM_OR_SHAPE_INVALID", source)
    candidate = _sgc_features(node_features[None, :, :], adjacency, target_index)
    if candidate.shape[1] != coefficient.shape[0]:
        return _blocked("cross_asset_gnn", symbol, "GNN_PORTABLE_MODEL_CHECKSUM_OR_SHAPE_INVALID", source)
    expected_return = float(candidate[0] @ coefficient + intercept)
    cost = float(contract["transactionCost"])
    probabilities = _probabilities(expected_return, sigma, cost)
    return _base_prediction(
        source,
        timestamp=timestamp,
        probabilities=probabilities,
        expected_return=expected_return,
        cost=cost,
    )


def _infer_vision(
    source: dict[str, Any], asset: dict[str, Any], contracts: dict[str, Any],
    now_value: Any, maximum_age_seconds: int,
) -> dict[str, Any]:
    symbol = str(source.get("symbol") or "").strip().upper()
    artifact = source.get("portableArtifact")
    if not isinstance(artifact, dict) or not _artifact_checksum_valid(artifact):
        return _blocked("candlestick_vision", symbol, "VISION_PORTABLE_ARTIFACT_INVALID", source)
    if artifact.get("contractVersion") == VISION_V2_ARTIFACT_CONTRACT:
        return _infer_vision_v2(source, asset, contracts, now_value, maximum_age_seconds, artifact)
    context = int(artifact.get("contextLength") or 0)
    horizon = int(artifact.get("horizon") or 0)
    stride = int(artifact.get("sampleStride") or 0)
    alpha = _finite(artifact.get("alpha"))
    if (
        artifact.get("contractVersion") != VISION_PORTABLE_ARTIFACT_CONTRACT
        or artifact.get("algorithm") != "candlestick_vision"
        or artifact.get("modelVersion") != source.get("modelVersion")
        or str(artifact.get("symbol") or "").upper() != symbol
        or context != 64
        or horizon != 5
        or not 1 <= stride <= 15
        or alpha is None
    ):
        return _blocked("candlestick_vision", symbol, "VISION_PORTABLE_ARTIFACT_CONTRACT_MISMATCH", source)
    parsed = _valid_ohlcv_window(asset)
    if parsed is None:
        return _blocked("candlestick_vision", symbol, "VISION_CURRENT_CAUSAL_STATE_UNAVAILABLE", source)
    times, opens, highs, lows, closes, volumes = parsed
    if len(times) < context or not np.all(np.diff(times[-context:]) == 60_000):
        return _blocked("candlestick_vision", symbol, "VISION_CURRENT_CAUSAL_STATE_UNAVAILABLE", source)
    selected = slice(len(times) - context, len(times))
    baseline = _baseline_candle_features(
        opens[selected], highs[selected], lows[selected], closes[selected], volumes[selected]
    )
    vision = np.concatenate(
        (
            baseline,
            _patch_attention(
                _render_candles(
                    opens[selected], highs[selected], lows[selected],
                    closes[selected], volumes[selected]
                )
            ),
        )
    )
    latest_ms = int(times[-1] + 60_000)
    timestamp = _iso(latest_ms)
    contract = _decision_contract(contracts, symbol, timestamp)
    if contract is None or not _fresh(latest_ms, now_value, maximum_age_seconds):
        return _blocked("candlestick_vision", symbol, "VISION_CURRENT_DECISION_CONTRACT_OR_FRESHNESS_INVALID", source)
    coefficient = np.asarray(artifact.get("coefficient"), dtype=np.float64)
    intercept = _finite(artifact.get("intercept"))
    sigma = _finite(artifact.get("residualSigma"))
    expected_checksum = str(artifact.get("modelChecksum") or "")
    computed_checksum = _model_hash(
        coefficient,
        np.asarray([intercept if intercept is not None else np.nan]),
        contract=VISION_INPUT_CONTRACT,
        parameters={
            "symbol": symbol,
            "context": context,
            "horizon": horizon,
            "alpha": alpha,
            "image": [3, 32, 64],
            "patch": [8, 8],
            "sampleStride": stride,
        },
    )
    if (
        coefficient.ndim != 1
        or coefficient.shape[0] != vision.shape[0]
        or intercept is None
        or sigma is None
        or sigma < 0
        or not np.all(np.isfinite(coefficient))
        or computed_checksum != expected_checksum
        or str(source.get("modelVersion") or "") != f"candle-patch-attention-v1-{computed_checksum[:16]}"
    ):
        return _blocked("candlestick_vision", symbol, "VISION_PORTABLE_MODEL_CHECKSUM_OR_SHAPE_INVALID", source)
    expected_return = float(vision @ coefficient + intercept)
    cost = float(contract["transactionCost"])
    probabilities = _probabilities(expected_return, sigma, cost)
    return _base_prediction(
        source,
        timestamp=timestamp,
        probabilities=probabilities,
        expected_return=expected_return,
        cost=cost,
    )


def _infer_vision_v2(
    source: dict[str, Any], asset: dict[str, Any], contracts: dict[str, Any],
    now_value: Any, maximum_age_seconds: int, artifact: dict[str, Any],
) -> dict[str, Any]:
    symbol = str(source.get("symbol") or "").strip().upper()
    context = int(artifact.get("contextLength") or 0)
    horizon = int(artifact.get("horizon") or 0)
    core = {
        key: value for key, value in artifact.items()
        if key not in {"artifactChecksum", "modelChecksum", "modelVersion"}
    }
    expected_checksum = str(artifact.get("modelChecksum") or "")
    model_version = str(artifact.get("modelVersion") or "")
    class_returns = artifact.get("classExpectedReturns")
    sharp_feature_contract = artifact.get("sharpEpisodeFeatureContractVersion")
    sharp_head_contract = artifact.get("sharpEpisodeOutcomeHead")
    sharp_proven = (
        sharp_head_contract.get("classificationValueProven")
        if isinstance(sharp_head_contract, dict) else None
    )
    if (
        artifact.get("algorithm") != "candlestick_vision"
        or str(artifact.get("symbol") or "").upper() != symbol
        or model_version != str(source.get("modelVersion") or "")
        or context != 64 or horizon != 5
        or vision_portable_checksum(core) != expected_checksum
        or model_version != f"candlestick-tiny-vit-v2-{expected_checksum[:16]}"
        or not isinstance(class_returns, list) or len(class_returns) != 3
        or sharp_feature_contract not in {None, SHARP_EPISODE_FEATURE_CONTRACT}
        or (
            sharp_feature_contract == SHARP_EPISODE_FEATURE_CONTRACT
            and (
                artifact.get("sharpEpisodeFeatureNames") != list(SHARP_EPISODE_FEATURE_NAMES)
                or not isinstance(sharp_head_contract, dict)
                or sharp_head_contract.get("labels") != list(SHARP_EPISODE_OUTCOMES)
                or sharp_head_contract.get("contextContractVersion") != SHARP_EPISODE_CONTEXT_CONTRACT
                or sharp_head_contract.get("definitionVersion") != SHARP_EPISODE_DEFINITION
                or sharp_head_contract.get("proofContract") != sharp_episode_proof_contract()
                or not isinstance(sharp_head_contract.get("enabled"), bool)
                or not isinstance(sharp_proven, bool)
                or (sharp_proven and sharp_head_contract.get("enabled") is not True)
                or sharp_head_contract.get("outcomeFieldsAreTargetOnly") is not True
                or sharp_head_contract.get("promotionAuthority") is not False
                or sharp_head_contract.get("executionAuthority") is not False
            )
        )
    ):
        return _blocked("candlestick_vision", symbol, "VISION_PORTABLE_ARTIFACT_CONTRACT_MISMATCH", source)
    parsed = _valid_ohlcv_window(asset)
    if parsed is None:
        return _blocked("candlestick_vision", symbol, "VISION_CURRENT_CAUSAL_STATE_UNAVAILABLE", source)
    times, opens, highs, lows, closes, volumes = parsed
    if len(times) < context or not np.all(np.diff(times[-context:]) == 60_000):
        return _blocked("candlestick_vision", symbol, "VISION_CURRENT_CAUSAL_STATE_UNAVAILABLE", source)
    selected = slice(len(times) - context, len(times))
    raw = _baseline_candle_features(
        opens[selected], highs[selected], lows[selected], closes[selected], volumes[selected]
    )
    current_sharp_descriptor: dict[str, Any] | None = None
    if sharp_feature_contract == SHARP_EPISODE_FEATURE_CONTRACT:
        sharp_features, current_sharp_descriptor = sharp_episode_features(
            opens[selected], highs[selected], lows[selected], closes[selected], volumes[selected]
        )
        raw = np.concatenate((raw, sharp_features))
        if int(artifact.get("rawFeatureCount") or 0) != len(raw):
            return _blocked("candlestick_vision", symbol, "VISION_PORTABLE_MODEL_CHECKSUM_OR_SHAPE_INVALID", source)
    image = _render_candles(
        opens[selected], highs[selected], lows[selected], closes[selected], volumes[selected]
    )
    try:
        probability_matrix, attention = vision_numpy_forward(
            image[None, ...], raw[None, :], artifact
        )
        class_return_array = np.asarray(class_returns, dtype=np.float64)
        sharp_probability_matrix = numpy_sharp_episode_forward(
            image[None, ...], raw[None, :], artifact
        )
    except (KeyError, TypeError, ValueError, FloatingPointError):
        return _blocked("candlestick_vision", symbol, "VISION_PORTABLE_MODEL_CHECKSUM_OR_SHAPE_INVALID", source)
    if (
        probability_matrix.shape != (1, 3)
        or attention.shape != (1, 32)
        or not np.all(np.isfinite(probability_matrix))
        or not np.all(np.isfinite(attention))
        or not np.all(np.isfinite(class_return_array))
        or (
            sharp_probability_matrix is not None
            and (
                sharp_probability_matrix.shape != (1, 4)
                or not np.all(np.isfinite(sharp_probability_matrix))
            )
        )
        or (
            sharp_feature_contract == SHARP_EPISODE_FEATURE_CONTRACT
            and isinstance(sharp_head_contract, dict)
            and bool(sharp_head_contract["enabled"])
            != (sharp_probability_matrix is not None)
        )
    ):
        return _blocked("candlestick_vision", symbol, "VISION_PORTABLE_MODEL_CHECKSUM_OR_SHAPE_INVALID", source)
    latest_ms = int(times[-1] + 60_000)
    timestamp = _iso(latest_ms)
    contract = _decision_contract(contracts, symbol, timestamp)
    if contract is None or not _fresh(latest_ms, now_value, maximum_age_seconds):
        return _blocked("candlestick_vision", symbol, "VISION_CURRENT_DECISION_CONTRACT_OR_FRESHNESS_INVALID", source)
    probability = probability_matrix[0]
    probabilities = {"-1": float(probability[0]), "0": float(probability[1]), "1": float(probability[2])}
    result = _base_prediction(
        source,
        timestamp=timestamp,
        probabilities=probabilities,
        expected_return=float(probability @ class_return_array),
        cost=float(contract["transactionCost"]),
    )
    time_importance = attention[0].reshape(4, 8).sum(axis=0)
    result["interpretability"] = {
        "contractVersion": "candlestick-vision-explanation-v1",
        "causalExplanationOnly": True,
        "promotionAuthority": False,
        "namedPatterns": named_candlestick_patterns(
            opens[selected], highs[selected], lows[selected], closes[selected]
        ),
        "patchImportance": attention[0].tolist(),
        "timeBlockImportance": time_importance.tolist(),
        "mostAttendedTimeBlock": int(np.argmax(time_importance)),
        "sharpEpisodeResearch": {
            "contractVersion": SHARP_EPISODE_CONTEXT_CONTRACT,
            "definitionVersion": SHARP_EPISODE_DEFINITION,
            "status": "active_episode" if current_sharp_descriptor is not None else "no_active_episode",
            "currentCausalDescriptor": (
                {
                    key: value for key, value in current_sharp_descriptor.items()
                    if key not in {"eventStartIndex", "eventEndIndex"}
                }
                if current_sharp_descriptor is not None else None
            ),
            "outcomeProbabilities": (
                {
                    label: float(sharp_probability_matrix[0, index])
                    for index, label in enumerate(SHARP_EPISODE_OUTCOMES)
                }
                if current_sharp_descriptor is not None and sharp_probability_matrix is not None
                else None
            ),
            "proofContract": (
                sharp_head_contract["proofContract"]
                if isinstance(sharp_head_contract, dict) else None
            ),
            "classificationValueProven": bool(sharp_proven),
            "unprovenResearchProbability": bool(
                current_sharp_descriptor is not None
                and sharp_probability_matrix is not None
                and sharp_proven is False
            ),
            "outcomeFieldsAreTargetOnly": True,
            "historicalOutcomesUsedAtInference": False,
            "participantIntentClaimed": False,
            "promotionAuthority": False,
            "executionAuthority": False,
        },
    }
    return result


def run_stable_specialist_inference(request: dict[str, Any]) -> dict[str, Any]:
    raw_assets = request.get("assets")
    raw_artifacts = request.get("artifacts")
    raw_contracts = request.get("decisionContracts")
    assets = {
        str(value.get("symbol") or "").strip().upper(): value
        for value in (raw_assets if isinstance(raw_assets, list) else [])
        if isinstance(value, dict) and str(value.get("symbol") or "").strip()
    }
    artifacts = raw_artifacts if isinstance(raw_artifacts, list) else []
    contracts = raw_contracts if isinstance(raw_contracts, dict) else {}
    maximum_age = max(60, min(900, int(request.get("maxStateAgeSeconds") or 180)))
    outputs: list[dict[str, Any]] = []
    for source in artifacts[:24]:
        if not isinstance(source, dict):
            continue
        algorithm = str(source.get("algorithm") or "")
        symbol = str(source.get("symbol") or "").strip().upper()
        input_contract = source.get("inputContract")
        if (
            algorithm not in SUPPORTED
            or not symbol
            or not isinstance(input_contract, dict)
            or input_contract.get("pointInTimeSafe") is not True
            or source.get("modelVersion") is None
            or source.get("modelType") is None
        ):
            outputs.append(_blocked(algorithm, symbol, "SPECIALIST_STABLE_SOURCE_CONTRACT_INVALID", source))
            continue
        try:
            if algorithm == "diffusion_scenarios":
                if input_contract.get("version") != DIFFUSION_CONTRACT:
                    raise ValueError("DIFFUSION_INPUT_CONTRACT_MISMATCH")
                outputs.append(_infer_diffusion(
                    source, assets.get(symbol) or {}, contracts,
                    request.get("now"), maximum_age,
                ))
            elif algorithm == "cross_asset_gnn":
                if input_contract.get("version") != GNN_INPUT_CONTRACT:
                    raise ValueError("GNN_INPUT_CONTRACT_MISMATCH")
                outputs.append(_infer_gnn(
                    source, assets, contracts, request.get("now"), maximum_age,
                ))
            else:
                if input_contract.get("version") not in {
                    VISION_INPUT_CONTRACT, VISION_V2_INPUT_CONTRACT
                }:
                    raise ValueError("VISION_INPUT_CONTRACT_MISMATCH")
                outputs.append(_infer_vision(
                    source, assets.get(symbol) or {}, contracts,
                    request.get("now"), maximum_age,
                ))
        except Exception as error:  # one corrupt artifact cannot hide others
            reason = f"SPECIALIST_STABLE_INFERENCE_FAILED:{type(error).__name__.upper()}"
            outputs.append(_blocked(algorithm, symbol, reason, source))
    return {
        "contractVersion": BUNDLE_CONTRACT,
        "stage": "research_shadow",
        "researchOnly": True,
        "shadowOnly": True,
        "executionAllowed": False,
        "effectiveDecisionWeight": 0.0,
        "generatedAt": request.get("now") or datetime.now(timezone.utc).isoformat(),
        "outputs": outputs,
    }
