"""Bounded causal cross-asset and candlestick-vision shadow experts.

Both experts are deliberately research-only.  Samples are built independently
inside each source window, the chronological partitions are purged, and the
locked OOS partition is never used to fit or select the model.  A prediction is
returned only when the specialist adds positive paired OOS value over a simpler
same-clock baseline and its complete data/model lineage is hashable.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import erf, sqrt
from struct import pack
from typing import Any, Callable

import numpy as np

from .vision_transformer import (
    SHARP_EPISODE_CHECKSUM_CONTRACT,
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
    sharp_episode_outcome,
    train_tiny_vit,
)


CONTRACT_VERSION = "specialist-shadow-v1"
GNN_INPUT_CONTRACT = "pit-synchronized-sgc-dual-timescale-v1"
VISION_INPUT_CONTRACT = "causal-candle-raster-patch-attention-v1"
OUTCOME_CONTRACT = "close_to_close_m1_5m_net_cost_v1"
GNN_PORTABLE_ARTIFACT_CONTRACT = "gnn-portable-sgc-ridge-v1"
VISION_PORTABLE_ARTIFACT_CONTRACT = "vision-portable-patch-ridge-v1"
VISION_SUPERVISION_CONTRACT = "vision-unified-supervision-v1"
VISION_SUPERVISION_CHECKSUM_CONTRACT = "vision-supervision-sha256-f64be-v1"
SHARP_CONTEXT_ROW_VALIDATION_CONTRACT = "vision-sharp-context-row-validation-v1"
SHARP_CONTEXT_MAX_QUARANTINED_ROWS = 16
SHARP_CONTEXT_MAX_QUARANTINED_FRACTION = 0.01


def _base(algorithm: str, status: str, blockers: list[str]) -> dict[str, Any]:
    return {
        "contractVersion": CONTRACT_VERSION,
        "algorithm": algorithm,
        "status": status,
        "stage": "research_shadow",
        "researchOnly": True,
        "shadowOnly": True,
        "executionAllowed": False,
        "effectiveDecisionWeight": 0.0,
        "readiness": {"ready": not blockers, "blockers": blockers},
        "feedbackContract": {
            "sink": "ModelPrediction",
            "eligibleWhenPredicted": True,
            "executionAuthority": False,
        },
    }


def _parse_timestamp(value: Any) -> int | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return int(parsed.timestamp() * 1_000)


def _canonical_hash(value: Any) -> str:
    import json

    return sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _supervision_checksum_value(value: Any) -> Any:
    """Cross-language canonical form: every JSON number is IEEE-754 f64 BE."""
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, (int, float)):
        numeric = float(value)
        if not np.isfinite(numeric):
            raise ValueError("VISION_SUPERVISION_CHECKSUM_NONFINITE_NUMBER")
        if numeric == 0.0:
            numeric = 0.0
        return f"f64be:{pack('>d', numeric).hex()}"
    if isinstance(value, list):
        return [_supervision_checksum_value(item) for item in value]
    if isinstance(value, dict):
        return {
            str(key): _supervision_checksum_value(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    raise ValueError("VISION_SUPERVISION_CHECKSUM_VALUE_INVALID")


def _supervision_checksum(value: Any) -> str:
    return sha256(json.dumps(
        _supervision_checksum_value(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode()).hexdigest()


def _model_hash(*arrays: np.ndarray, contract: str, parameters: dict[str, Any]) -> str:
    digest = sha256(contract.encode())
    digest.update(_canonical_hash(parameters).encode())
    for array in arrays:
        contiguous = np.ascontiguousarray(array, dtype=np.float64)
        digest.update(str(contiguous.shape).encode())
        digest.update(contiguous.tobytes())
    return digest.hexdigest()


def _normal_cdf(value: float) -> float:
    return 0.5 * (1.0 + erf(value / sqrt(2.0)))


def _probabilities(mean: float, sigma: float, cost: float) -> dict[str, float]:
    bounded_sigma = max(float(sigma), 1e-8)
    down = _normal_cdf((-cost - mean) / bounded_sigma)
    up = 1.0 - _normal_cdf((cost - mean) / bounded_sigma)
    flat = max(0.0, 1.0 - down - up)
    mass = np.asarray([down, flat, up], dtype=np.float64)
    mass /= max(float(mass.sum()), 1e-12)
    return {"-1": float(mass[0]), "0": float(mass[1]), "1": float(mass[2])}


def _actions(values: np.ndarray, cost: float) -> np.ndarray:
    return np.where(values > cost, 1.0, np.where(values < -cost, -1.0, 0.0))


def _net_returns(predicted: np.ndarray, actual: np.ndarray, cost: float) -> np.ndarray:
    actions = _actions(predicted, cost)
    return actions * actual - (actions != 0).astype(np.float64) * cost


def _paired_block_lower(differences: np.ndarray, seed: int, block: int = 32) -> float:
    values = np.asarray(differences, dtype=np.float64)
    if len(values) < 64 or not np.all(np.isfinite(values)):
        return float("-inf")
    rng = np.random.default_rng(seed)
    width = max(4, min(block, len(values)))
    starts = np.arange(0, len(values) - width + 1)
    estimates: list[float] = []
    required = int(np.ceil(len(values) / width))
    for _ in range(400):
        chosen = rng.choice(starts, size=required, replace=True)
        sample = np.concatenate([values[index : index + width] for index in chosen])[
            : len(values)
        ]
        estimates.append(float(np.mean(sample)))
    return float(np.quantile(estimates, 0.05))


@dataclass(frozen=True)
class _Partitions:
    train: np.ndarray
    validation: np.ndarray
    locked_oos: np.ndarray
    train_and_validation: np.ndarray
    lineage: dict[str, Any]


def _purged_partitions(
    decision_times: np.ndarray,
    window_ids: np.ndarray,
    purge_samples: int,
) -> _Partitions | None:
    total = len(decision_times)
    if total < 1_200:
        return None
    order = np.argsort(decision_times, kind="stable")
    train_boundary = int(total * 0.60)
    validation_boundary = int(total * 0.80)
    purge = max(1, int(purge_samples))
    train = order[: max(0, train_boundary - purge)]
    validation = order[
        min(total, train_boundary + purge) : max(0, validation_boundary - purge)
    ]
    locked = order[min(total, validation_boundary + purge) :]
    train_and_validation = order[: max(0, validation_boundary - purge)]
    if len(train) < 512 or len(validation) < 192 or len(locked) < 500:
        return None

    def evidence(indices: np.ndarray) -> dict[str, Any]:
        values = decision_times[indices]
        return {
            "samples": int(len(indices)),
            "start": datetime.fromtimestamp(
                int(np.min(values)) / 1_000, tz=timezone.utc
            ).isoformat().replace("+00:00", "Z"),
            "end": datetime.fromtimestamp(
                int(np.max(values)) / 1_000, tz=timezone.utc
            ).isoformat().replace("+00:00", "Z"),
            "sourceWindowIds": sorted(set(str(window_ids[index]) for index in indices)),
        }

    return _Partitions(
        train=train,
        validation=validation,
        locked_oos=locked,
        train_and_validation=train_and_validation,
        lineage={
            "method": "purged_chronological_60_20_20_locked_oos",
            "purgeSamplesPerBoundary": purge,
            "train": evidence(train),
            "validation": evidence(validation),
            "lockedOos": evidence(locked),
            "lockedOosFitOrSelectionAllowed": False,
        },
    )


def _ridge_select(
    train_x: np.ndarray,
    train_y: np.ndarray,
    validation_x: np.ndarray,
    validation_y: np.ndarray,
) -> tuple[float, Any]:
    # Current-state portable inference imports the numeric/hash helpers in
    # this module but never fits a model.  Importing scikit-learn eagerly made
    # every one-minute advisory subprocess pay the SciPy/sklearn cold-start
    # cost while the host was already busy with research training.  Keep that
    # dependency on the training path only.
    from sklearn.linear_model import Ridge
    best_alpha = 1.0
    best_loss = float("inf")
    for alpha in (0.1, 1.0, 10.0, 100.0):
        model = Ridge(alpha=alpha, fit_intercept=True)
        model.fit(train_x, train_y)
        loss = float(np.mean((model.predict(validation_x) - validation_y) ** 2))
        if loss < best_loss:
            best_alpha = alpha
            best_loss = loss
    selected = Ridge(alpha=best_alpha, fit_intercept=True)
    selected.fit(train_x, train_y)
    return best_alpha, selected


def _incremental_evidence(
    candidate_validation: np.ndarray,
    baseline_validation: np.ndarray,
    validation_y: np.ndarray,
    candidate_oos: np.ndarray,
    baseline_oos: np.ndarray,
    oos_y: np.ndarray,
    cost: float,
    seed: int,
) -> dict[str, Any]:
    candidate_validation_net = _net_returns(candidate_validation, validation_y, cost)
    baseline_validation_net = _net_returns(baseline_validation, validation_y, cost)
    candidate_oos_net = _net_returns(candidate_oos, oos_y, cost)
    baseline_oos_net = _net_returns(baseline_oos, oos_y, cost)
    differences = candidate_oos_net - baseline_oos_net
    candidate_actions = _actions(candidate_oos, cost)
    active = candidate_actions != 0
    directional_hit = (
        float(np.mean(candidate_actions[active] == np.sign(oos_y[active])))
        if np.any(active)
        else 0.0
    )
    validation_difference = float(
        np.mean(candidate_validation_net - baseline_validation_net)
    )
    oos_difference = float(np.mean(differences))
    lower = _paired_block_lower(differences, seed)
    proven = (
        len(oos_y) >= 500
        and validation_difference > 0.0
        and oos_difference > 0.0
        and lower > 0.0
        and int(np.sum(active)) >= 48
    )
    return {
        "validationNetReturnDifference": validation_difference,
        "lockedOosNetReturnDifference": oos_difference,
        "pairedBlockBootstrap90CiLower": lower,
        "lockedOosCandidateNetReturn": float(np.sum(candidate_oos_net)),
        "lockedOosBaselineNetReturn": float(np.sum(baseline_oos_net)),
        "lockedOosCandidateActivePredictions": int(np.sum(active)),
        "lockedOosCandidateDirectionalHitRate": directional_hit,
        "incrementalValueProven": bool(proven),
    }


@dataclass(frozen=True)
class _GnnDataset:
    node_features: np.ndarray
    targets: np.ndarray
    decision_times: np.ndarray
    window_ids: np.ndarray
    symbols: list[str]
    target_index: int
    latest_features: np.ndarray
    latest_decision_ms: int
    source_checksum: str


def _valid_price_series(asset: dict[str, Any]) -> tuple[np.ndarray, np.ndarray] | None:
    timestamps = list(asset.get("timestamps") or [])
    closes = list(asset.get("closes") or [])
    if len(timestamps) != len(closes) or len(closes) < 96:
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
    if np.any(np.diff(times) <= 0):
        return None
    return times, prices


def _gnn_dataset(
    request: dict[str, Any], target_symbol: str, context: int, horizon: int
) -> _GnnDataset | None:
    raw_windows = request.get("historicalWindows")
    if not isinstance(raw_windows, list):
        return None
    sample_features: list[np.ndarray] = []
    targets: list[float] = []
    decision_times: list[int] = []
    window_ids: list[str] = []
    latest: tuple[int, np.ndarray] | None = None
    canonical_sources: list[dict[str, Any]] = []
    common_symbols: set[str] | None = None
    for window_number, raw_window in enumerate(raw_windows):
        if not isinstance(raw_window, dict):
            continue
        identifier = str(raw_window.get("sourceWindowId") or f"window-{window_number}")
        assets = raw_window.get("assets")
        if not isinstance(assets, list):
            continue
        parsed_assets: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for raw_asset in assets:
            if not isinstance(raw_asset, dict):
                continue
            symbol = str(raw_asset.get("symbol") or "").strip().upper()
            parsed = _valid_price_series(raw_asset)
            if symbol and parsed is not None and symbol not in parsed_assets:
                parsed_assets[symbol] = parsed
        if target_symbol not in parsed_assets or len(parsed_assets) < 3:
            continue
        symbols_here = set(parsed_assets)
        common_symbols = symbols_here if common_symbols is None else common_symbols & symbols_here
        if common_symbols is None or target_symbol not in common_symbols:
            continue

        maps = {
            symbol: {int(at): float(price) for at, price in zip(times, prices)}
            for symbol, (times, prices) in parsed_assets.items()
        }
        common_times = sorted(set.intersection(*(set(values) for values in maps.values())))
        if len(common_times) < context + horizon + 32:
            continue
        symbols = sorted(parsed_assets)
        times = np.asarray(common_times, dtype=np.int64)
        prices = np.asarray(
            [[maps[symbol][int(at)] for at in times] for symbol in symbols],
            dtype=np.float64,
        )
        exact = np.diff(times) == 60_000
        returns = np.diff(np.log(prices), axis=1)
        target_index = symbols.index(target_symbol)
        for decision_index in range(context, len(times) - horizon):
            if not np.all(exact[decision_index - context : decision_index + horizon]):
                continue
            history = returns[:, decision_index - context : decision_index]
            scale = np.maximum(np.std(history, axis=1, keepdims=True), 1e-7)
            normalized = np.clip(history / scale, -12.0, 12.0)
            tail = normalized[:, -min(16, context) :]
            summaries = np.column_stack(
                (
                    normalized.mean(axis=1),
                    normalized.std(axis=1),
                    normalized[:, -1],
                    normalized[:, -min(5, context) :].mean(axis=1),
                    np.max(normalized, axis=1),
                    np.min(normalized, axis=1),
                )
            )
            sample_features.append(np.column_stack((tail, summaries)))
            targets.append(
                float(np.log(prices[target_index, decision_index + horizon] / prices[target_index, decision_index]))
            )
            decision_times.append(int(times[decision_index] + 60_000))
            window_ids.append(identifier)
        if len(times) > context and np.all(exact[-context:]):
            history = returns[:, -context:]
            scale = np.maximum(np.std(history, axis=1, keepdims=True), 1e-7)
            normalized = np.clip(history / scale, -12.0, 12.0)
            candidate_latest = np.column_stack(
                (
                    normalized[:, -min(16, context) :],
                    normalized.mean(axis=1),
                    normalized.std(axis=1),
                    normalized[:, -1],
                    normalized[:, -min(5, context) :].mean(axis=1),
                    np.max(normalized, axis=1),
                    np.min(normalized, axis=1),
                )
            )
            latest_clock = int(times[-1] + 60_000)
            if latest is None or latest_clock > latest[0]:
                latest = (latest_clock, candidate_latest)
        canonical_sources.append(
            {
                "sourceWindowId": identifier,
                "symbols": symbols,
                "timestamps": common_times,
                "closeHashes": {
                    symbol: sha256(np.ascontiguousarray(prices[index]).tobytes()).hexdigest()
                    for index, symbol in enumerate(symbols)
                },
            }
        )
    if not sample_features or latest is None:
        return None
    # All accepted windows must expose one stable node order.  A partial node
    # universe would make graph columns change meaning across time.
    expected_shape = sample_features[0].shape
    if any(value.shape != expected_shape for value in sample_features):
        return None
    symbols = sorted(common_symbols or [])
    if len(symbols) != expected_shape[0] or target_symbol not in symbols:
        return None
    return _GnnDataset(
        node_features=np.asarray(sample_features, dtype=np.float64),
        targets=np.asarray(targets, dtype=np.float64),
        decision_times=np.asarray(decision_times, dtype=np.int64),
        window_ids=np.asarray(window_ids, dtype=object),
        symbols=symbols,
        target_index=symbols.index(target_symbol),
        latest_features=latest[1],
        latest_decision_ms=latest[0],
        source_checksum=_canonical_hash(canonical_sources),
    )


def _train_only_adjacency(features: np.ndarray) -> np.ndarray:
    nodes = features.shape[1]
    flattened = np.transpose(features, (1, 0, 2)).reshape(nodes, -1)
    correlation = np.corrcoef(flattened)
    correlation = np.nan_to_num(correlation, nan=0.0, posinf=0.0, neginf=0.0)
    correlation[np.abs(correlation) < 0.05] = 0.0
    np.fill_diagonal(correlation, 1.0)
    denominator = np.maximum(np.sum(np.abs(correlation), axis=1, keepdims=True), 1e-12)
    return correlation / denominator


def _sgc_features(features: np.ndarray, adjacency: np.ndarray, target: int) -> np.ndarray:
    one_hop = np.einsum("ij,bjf->bif", adjacency, features)
    two_hop = np.einsum("ij,bjf->bif", adjacency, one_hop)
    return np.column_stack(
        (
            features[:, target, :],
            one_hop[:, target, :],
            two_hop[:, target, :],
            one_hop.mean(axis=1),
        )
    )


def _freshness_blockers(latest_ms: int, request: dict[str, Any]) -> list[str]:
    now_ms = _parse_timestamp(request.get("now"))
    if now_ms is None:
        now_ms = int(datetime.now(timezone.utc).timestamp() * 1_000)
    maximum_age = max(60, min(900, int(request.get("maxStateAgeSeconds") or 180))) * 1_000
    if latest_ms > now_ms + 5_000:
        return ["LATEST_M1_DECISION_TIMESTAMP_FROM_FUTURE"]
    if now_ms - latest_ms > maximum_age:
        return ["LATEST_CLOSED_M1_SEQUENCE_STALE"]
    return []


def run_cross_asset_gnn(request: dict[str, Any]) -> dict[str, Any]:
    algorithm = "cross_asset_gnn"
    symbol = str(request.get("symbol") or "").strip().upper()
    context = int(request.get("contextLength") or 32)
    horizon = int(request.get("horizon") or 5)
    seed = int(request.get("seed") or 42)
    cost = max(0.0, float(request.get("transactionCostReturn") or 0.0))
    if not symbol or not 16 <= context <= 128 or not 2 <= horizon <= 16:
        result = _base(algorithm, "blocked", ["GNN_REQUEST_INVALID"])
        result["symbol"] = symbol or None
        return result
    dataset = _gnn_dataset(request, symbol, context, horizon)
    if dataset is None:
        result = _base(
            algorithm, "blocked", ["GNN_SYNCHRONIZED_CAUSAL_WINDOWS_INSUFFICIENT"]
        )
        result.update({"symbol": symbol, "modelType": "cross_asset_sgc_5m"})
        return result
    partitions = _purged_partitions(
        dataset.decision_times, dataset.window_ids, context + horizon
    )
    if partitions is None:
        result = _base(
            algorithm, "blocked", ["GNN_PURGED_PARTITIONS_OR_LOCKED_OOS_TOO_SMALL"]
        )
        result.update({"symbol": symbol, "modelType": "cross_asset_sgc_5m"})
        return result

    adjacency = _train_only_adjacency(dataset.node_features[partitions.train])
    baseline = dataset.node_features[:, dataset.target_index, :]
    candidate = _sgc_features(dataset.node_features, adjacency, dataset.target_index)
    baseline_alpha, baseline_model = _ridge_select(
        baseline[partitions.train],
        dataset.targets[partitions.train],
        baseline[partitions.validation],
        dataset.targets[partitions.validation],
    )
    candidate_alpha, candidate_model = _ridge_select(
        candidate[partitions.train],
        dataset.targets[partitions.train],
        candidate[partitions.validation],
        dataset.targets[partitions.validation],
    )
    evidence = _incremental_evidence(
        candidate_model.predict(candidate[partitions.validation]),
        baseline_model.predict(baseline[partitions.validation]),
        dataset.targets[partitions.validation],
        candidate_model.predict(candidate[partitions.locked_oos]),
        baseline_model.predict(baseline[partitions.locked_oos]),
        dataset.targets[partitions.locked_oos],
        cost,
        seed,
    )
    # Refit only on train+validation after the locked OOS comparison.  Locked
    # OOS remains untouched and cannot alter architecture or alpha.
    from sklearn.linear_model import Ridge

    final_model = Ridge(alpha=candidate_alpha, fit_intercept=True)
    final_model.fit(
        candidate[partitions.train_and_validation],
        dataset.targets[partitions.train_and_validation],
    )
    latest_candidate = _sgc_features(
        dataset.latest_features[None, :, :], adjacency, dataset.target_index
    )
    predicted_return = float(final_model.predict(latest_candidate)[0])
    residual_sigma = float(
        np.std(
            dataset.targets[partitions.train]
            - candidate_model.predict(candidate[partitions.train])
        )
    )
    probabilities = _probabilities(predicted_return, residual_sigma, cost)
    prediction = int(max(probabilities, key=probabilities.get))
    architecture_checksum = _model_hash(
        adjacency,
        np.asarray(final_model.coef_),
        np.asarray([final_model.intercept_]),
        contract=GNN_INPUT_CONTRACT,
        parameters={
            "symbols": dataset.symbols,
            "target": symbol,
            "context": context,
            "horizon": horizon,
            "alpha": candidate_alpha,
        },
    )
    lineage_checksum = _canonical_hash(
        {
            "sourceChecksum": dataset.source_checksum,
            "split": partitions.lineage,
            "contract": GNN_INPUT_CONTRACT,
        }
    )
    blockers: list[str] = []
    if not evidence["incrementalValueProven"]:
        blockers.append("GNN_INCREMENTAL_OOS_VALUE_NOT_PROVEN")
    blockers.extend(_freshness_blockers(dataset.latest_decision_ms, request))
    if not all(len(value) == 64 for value in (
        dataset.source_checksum, architecture_checksum, lineage_checksum
    )):
        blockers.append("GNN_LINEAGE_OR_CHECKSUM_INVALID")
    status = "blocked" if blockers else "predicted"
    model_version = f"cross-asset-sgc-v1-{architecture_checksum[:16]}"
    artifact_payload: dict[str, Any] = {
        "contractVersion": GNN_PORTABLE_ARTIFACT_CONTRACT,
        "algorithm": algorithm,
        "modelVersion": model_version,
        "symbol": symbol,
        "symbols": dataset.symbols,
        "targetIndex": dataset.target_index,
        "contextLength": context,
        "horizon": horizon,
        "alpha": candidate_alpha,
        "adjacency": np.asarray(adjacency, dtype=np.float64).tolist(),
        "coefficient": np.asarray(final_model.coef_, dtype=np.float64).tolist(),
        "intercept": float(final_model.intercept_),
        "residualSigma": residual_sigma,
        "modelChecksum": architecture_checksum,
    }
    portable_artifact = {
        **artifact_payload,
        "artifactChecksum": _canonical_hash(artifact_payload),
    }
    result = _base(algorithm, status, blockers)
    result.update(
        {
            "symbol": symbol,
            "timeframe": "M1",
            "horizon": f"{horizon}m",
            "timestamp": datetime.fromtimestamp(
                dataset.latest_decision_ms / 1_000, tz=timezone.utc
            ).isoformat().replace("+00:00", "Z"),
            "modelType": "cross_asset_sgc_5m",
            "modelVersion": model_version,
            "architecture": "train_only_signed_adjacency_two_hop_sgc_ridge_cpu_v1",
            "inputContract": {
                "version": GNN_INPUT_CONTRACT,
                "source": "synchronized_closed_broker_m1_close",
                "nodeSymbols": dataset.symbols,
                "targetSymbol": symbol,
                "contextLength": context,
                "horizon": horizon,
                "graph": "signed_pearson_train_only_abs_threshold_0.05",
                "messagePassing": "two_hop_simplified_graph_convolution",
                "gapPolicy": "exact_60_second_within_source_window_only",
                "crossWindowBridgeAllowed": False,
                "split": partitions.lineage,
                "pointInTimeSafe": True,
                "featuresUsed": int(candidate.shape[1]),
            },
            "artifactLineage": {
                "sourceChecksum": dataset.source_checksum,
                "lineageChecksum": lineage_checksum,
                "modelChecksum": architecture_checksum,
                "checksumAlgorithm": "sha256",
            },
            "trainingEvidence": {
                "samples": int(len(dataset.targets)),
                "sourceWindowCount": int(len(set(dataset.window_ids))),
                "trainOnlyAdjacency": True,
                "baseline": "target_asset_causal_return_ridge",
                "baselineAlpha": baseline_alpha,
                "candidateAlpha": candidate_alpha,
                **evidence,
            },
            "portableArtifact": portable_artifact if not blockers else None,
            "prediction": prediction if not blockers else None,
            "probabilities": probabilities,
            "confidence": max(probabilities.values()),
            "expectedReturn": predicted_return,
            "transactionCostReturn": cost,
        }
    )
    return result


@dataclass(frozen=True)
class _VisionDataset:
    baseline: np.ndarray
    vision: np.ndarray
    targets: np.ndarray
    decision_times: np.ndarray
    window_ids: np.ndarray
    latest_baseline: np.ndarray
    latest_vision: np.ndarray
    latest_decision_ms: int
    source_checksum: str


def _valid_ohlcv_window(raw: dict[str, Any]) -> tuple[np.ndarray, ...] | None:
    fields = ("timestamps", "opens", "highs", "lows", "closes", "tickVolumes")
    values = [list(raw.get(field) or []) for field in fields]
    if len({len(value) for value in values}) != 1 or len(values[0]) < 96:
        return None
    parsed = [_parse_timestamp(value) for value in values[0]]
    if any(value is None for value in parsed):
        return None
    try:
        arrays = [np.asarray(value, dtype=np.float64) for value in values[1:]]
    except (TypeError, ValueError):
        return None
    times = np.asarray(parsed, dtype=np.int64)
    opens, highs, lows, closes, volumes = arrays
    if (
        np.any(np.diff(times) <= 0)
        or any(not np.all(np.isfinite(value)) for value in arrays)
        or np.any(opens <= 0)
        or np.any(lows <= 0)
        or np.any(closes <= 0)
        or np.any(highs < np.maximum(opens, closes))
        or np.any(lows > np.minimum(opens, closes))
        or np.any(volumes < 0)
    ):
        return None
    return times, opens, highs, lows, closes, volumes


def _render_candles(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    volumes: np.ndarray,
    height: int = 32,
) -> np.ndarray:
    width = len(closes)
    image = np.zeros((3, height, width), dtype=np.float64)
    low = float(np.min(lows))
    high = float(np.max(highs))
    span = max(high - low, max(float(closes[-1]) * 1e-8, 1e-12))

    def row(price: float) -> int:
        return int(np.clip(round((high - price) / span * (height - 1)), 0, height - 1))

    for column in range(width):
        wick_top, wick_bottom = sorted((row(float(highs[column])), row(float(lows[column]))))
        image[0, wick_top : wick_bottom + 1, column] = 0.35
        body_top, body_bottom = sorted((row(float(opens[column])), row(float(closes[column]))))
        direction = 1.0 if closes[column] >= opens[column] else -1.0
        image[0, body_top : body_bottom + 1, column] = direction
        image[1, row(float(closes[column])), column] = 1.0
    logged_volume = np.log1p(volumes)
    volume_floor = float(np.min(logged_volume))
    volume_span = max(float(np.max(logged_volume) - volume_floor), 1e-12)
    scaled_volume = (logged_volume - volume_floor) / volume_span
    for column, value in enumerate(scaled_volume):
        bars = max(1, int(round(float(value) * (height - 1))))
        image[2, height - bars :, column] = 1.0
    return image


def _patch_attention(image: np.ndarray, seed: int = 19) -> np.ndarray:
    channels, height, width = image.shape
    patch_height, patch_width = 8, 8
    tokens: list[np.ndarray] = []
    rows = height // patch_height
    columns = width // patch_width
    for row_index in range(rows):
        for column_index in range(columns):
            patch = image[
                :,
                row_index * patch_height : (row_index + 1) * patch_height,
                column_index * patch_width : (column_index + 1) * patch_width,
            ]
            channel_features = np.column_stack(
                (
                    patch.mean(axis=(1, 2)),
                    patch.std(axis=(1, 2)),
                    patch.max(axis=(1, 2)),
                    patch.min(axis=(1, 2)),
                )
            ).reshape(-1)
            position = np.asarray(
                [
                    row_index / max(1, rows - 1),
                    column_index / max(1, columns - 1),
                    np.sin(np.pi * column_index / max(1, columns - 1)),
                    np.cos(np.pi * column_index / max(1, columns - 1)),
                ],
                dtype=np.float64,
            )
            tokens.append(np.concatenate((channel_features, position)))
    token_matrix = np.asarray(tokens, dtype=np.float64)
    rng = np.random.default_rng(seed)
    width_in = token_matrix.shape[1]
    projection_width = 12
    q = rng.normal(0.0, 1.0 / sqrt(width_in), size=(width_in, projection_width))
    k = rng.normal(0.0, 1.0 / sqrt(width_in), size=(width_in, projection_width))
    v = rng.normal(0.0, 1.0 / sqrt(width_in), size=(width_in, projection_width))
    queries = token_matrix @ q
    keys = token_matrix @ k
    values = token_matrix @ v
    scores = queries @ keys.T / sqrt(projection_width)
    scores -= np.max(scores, axis=1, keepdims=True)
    attention = np.exp(np.clip(scores, -40.0, 40.0))
    attention /= np.maximum(attention.sum(axis=1, keepdims=True), 1e-12)
    attended = attention @ values
    return np.concatenate(
        (
            attended.mean(axis=0),
            attended.std(axis=0),
            attended.max(axis=0),
            token_matrix.mean(axis=0),
            token_matrix.std(axis=0),
        )
    )


def _baseline_candle_features(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    volumes: np.ndarray,
) -> np.ndarray:
    returns = np.diff(np.log(closes))
    ranges = np.maximum(highs - lows, closes * 1e-8)
    bodies = (closes - opens) / ranges
    logged_volume = np.log1p(volumes)
    volume_std = max(float(np.std(logged_volume)), 1e-8)
    volume_z = (logged_volume - float(np.mean(logged_volume))) / volume_std
    return np.concatenate(
        (
            returns[-16:] / max(float(np.std(returns)), 1e-7),
            bodies[-8:],
            volume_z[-8:],
            np.asarray(
                [
                    np.mean(returns),
                    np.std(returns),
                    np.mean(bodies),
                    np.std(bodies),
                    np.mean(ranges / np.maximum(closes, 1e-12)),
                    np.mean(volume_z[-5:]),
                ]
            ),
        )
    )


def _vision_dataset(
    request: dict[str, Any], context: int, horizon: int
) -> _VisionDataset | None:
    raw_windows = request.get("historicalWindows")
    if not isinstance(raw_windows, list):
        return None
    baseline: list[np.ndarray] = []
    vision: list[np.ndarray] = []
    targets: list[float] = []
    decision_times: list[int] = []
    window_ids: list[str] = []
    latest: tuple[int, np.ndarray, np.ndarray] | None = None
    canonical_sources: list[dict[str, Any]] = []
    sample_stride = max(1, min(15, int(request.get("sampleStride") or 1)))
    for number, raw in enumerate(raw_windows):
        if not isinstance(raw, dict):
            continue
        parsed = _valid_ohlcv_window(raw)
        if parsed is None:
            continue
        times, opens, highs, lows, closes, volumes = parsed
        identifier = str(raw.get("sourceWindowId") or f"window-{number}")
        exact = np.diff(times) == 60_000
        for decision_index in range(
            context - 1,
            len(times) - horizon,
            sample_stride,
        ):
            start = decision_index - context + 1
            if not np.all(exact[start : decision_index + horizon]):
                continue
            window_slice = slice(start, decision_index + 1)
            image = _render_candles(
                opens[window_slice], highs[window_slice], lows[window_slice],
                closes[window_slice], volumes[window_slice]
            )
            raw_features = _baseline_candle_features(
                opens[window_slice], highs[window_slice], lows[window_slice],
                closes[window_slice], volumes[window_slice]
            )
            baseline.append(raw_features)
            vision.append(np.concatenate((raw_features, _patch_attention(image))))
            targets.append(float(np.log(closes[decision_index + horizon] / closes[decision_index])))
            decision_times.append(int(times[decision_index] + 60_000))
            window_ids.append(identifier)
        if len(times) >= context and np.all(exact[-(context - 1) :]):
            current_slice = slice(len(times) - context, len(times))
            latest_baseline = _baseline_candle_features(
                opens[current_slice], highs[current_slice], lows[current_slice],
                closes[current_slice], volumes[current_slice]
            )
            latest_vision = np.concatenate(
                (
                    latest_baseline,
                    _patch_attention(
                        _render_candles(
                            opens[current_slice], highs[current_slice], lows[current_slice],
                            closes[current_slice], volumes[current_slice]
                        )
                    ),
                )
            )
            latest_clock = int(times[-1] + 60_000)
            if latest is None or latest_clock > latest[0]:
                latest = (latest_clock, latest_baseline, latest_vision)
        canonical_sources.append(
            {
                "sourceWindowId": identifier,
                "timestamps": [int(value) for value in times],
                "ohlcvHash": sha256(
                    np.ascontiguousarray(
                        np.column_stack((opens, highs, lows, closes, volumes))
                    ).tobytes()
                ).hexdigest(),
            }
        )
    if not baseline or latest is None:
        return None
    return _VisionDataset(
        baseline=np.asarray(baseline, dtype=np.float64),
        vision=np.asarray(vision, dtype=np.float64),
        targets=np.asarray(targets, dtype=np.float64),
        decision_times=np.asarray(decision_times, dtype=np.int64),
        window_ids=np.asarray(window_ids, dtype=object),
        latest_baseline=latest[1],
        latest_vision=latest[2],
        latest_decision_ms=latest[0],
        source_checksum=_canonical_hash(canonical_sources),
    )


def _run_legacy_candlestick_vision(request: dict[str, Any]) -> dict[str, Any]:
    algorithm = "candlestick_vision"
    symbol = str(request.get("symbol") or "").strip().upper()
    context = int(request.get("contextLength") or 64)
    horizon = int(request.get("horizon") or 5)
    seed = int(request.get("seed") or 42)
    sample_stride = max(1, min(15, int(request.get("sampleStride") or 1)))
    cost = max(0.0, float(request.get("transactionCostReturn") or 0.0))
    if not symbol or context != 64 or not 2 <= horizon <= 16:
        result = _base(algorithm, "blocked", ["VISION_REQUEST_INVALID"])
        result["symbol"] = symbol or None
        return result
    dataset = _vision_dataset(request, context, horizon)
    if dataset is None:
        result = _base(
            algorithm, "blocked", ["VISION_CAUSAL_RASTER_WINDOWS_INSUFFICIENT"]
        )
        result.update({"symbol": symbol, "modelType": "candlestick_patch_attention_5m"})
        return result
    partitions = _purged_partitions(
        dataset.decision_times, dataset.window_ids, context + horizon
    )
    if partitions is None:
        result = _base(
            algorithm, "blocked", ["VISION_PURGED_PARTITIONS_OR_LOCKED_OOS_TOO_SMALL"]
        )
        result.update({"symbol": symbol, "modelType": "candlestick_patch_attention_5m"})
        return result
    baseline_alpha, baseline_model = _ridge_select(
        dataset.baseline[partitions.train],
        dataset.targets[partitions.train],
        dataset.baseline[partitions.validation],
        dataset.targets[partitions.validation],
    )
    candidate_alpha, candidate_model = _ridge_select(
        dataset.vision[partitions.train],
        dataset.targets[partitions.train],
        dataset.vision[partitions.validation],
        dataset.targets[partitions.validation],
    )
    evidence = _incremental_evidence(
        candidate_model.predict(dataset.vision[partitions.validation]),
        baseline_model.predict(dataset.baseline[partitions.validation]),
        dataset.targets[partitions.validation],
        candidate_model.predict(dataset.vision[partitions.locked_oos]),
        baseline_model.predict(dataset.baseline[partitions.locked_oos]),
        dataset.targets[partitions.locked_oos],
        cost,
        seed,
    )
    from sklearn.linear_model import Ridge

    final_model = Ridge(alpha=candidate_alpha, fit_intercept=True)
    final_model.fit(
        dataset.vision[partitions.train_and_validation],
        dataset.targets[partitions.train_and_validation],
    )
    predicted_return = float(final_model.predict(dataset.latest_vision[None, :])[0])
    residual_sigma = float(
        np.std(
            dataset.targets[partitions.train]
            - candidate_model.predict(dataset.vision[partitions.train])
        )
    )
    probabilities = _probabilities(predicted_return, residual_sigma, cost)
    prediction = int(max(probabilities, key=probabilities.get))
    architecture_checksum = _model_hash(
        np.asarray(final_model.coef_),
        np.asarray([final_model.intercept_]),
        contract=VISION_INPUT_CONTRACT,
        parameters={
            "symbol": symbol,
            "context": context,
            "horizon": horizon,
            "alpha": candidate_alpha,
            "image": [3, 32, 64],
            "patch": [8, 8],
            "sampleStride": sample_stride,
        },
    )
    lineage_checksum = _canonical_hash(
        {
            "sourceChecksum": dataset.source_checksum,
            "split": partitions.lineage,
            "contract": VISION_INPUT_CONTRACT,
        }
    )
    blockers: list[str] = []
    if not evidence["incrementalValueProven"]:
        blockers.append("VISION_OOS_INCREMENTAL_VALUE_NOT_PROVEN")
    blockers.extend(_freshness_blockers(dataset.latest_decision_ms, request))
    if not all(len(value) == 64 for value in (
        dataset.source_checksum, architecture_checksum, lineage_checksum
    )):
        blockers.append("VISION_LINEAGE_OR_CHECKSUM_INVALID")
    status = "blocked" if blockers else "predicted"
    model_version = f"candle-patch-attention-v1-{architecture_checksum[:16]}"
    artifact_payload: dict[str, Any] = {
        "contractVersion": VISION_PORTABLE_ARTIFACT_CONTRACT,
        "algorithm": algorithm,
        "modelVersion": model_version,
        "symbol": symbol,
        "contextLength": context,
        "horizon": horizon,
        "sampleStride": sample_stride,
        "alpha": candidate_alpha,
        "coefficient": np.asarray(final_model.coef_, dtype=np.float64).tolist(),
        "intercept": float(final_model.intercept_),
        "residualSigma": residual_sigma,
        "modelChecksum": architecture_checksum,
    }
    portable_artifact = {
        **artifact_payload,
        "artifactChecksum": _canonical_hash(artifact_payload),
    }
    result = _base(algorithm, status, blockers)
    result.update(
        {
            "symbol": symbol,
            "timeframe": "M1",
            "horizon": f"{horizon}m",
            "timestamp": datetime.fromtimestamp(
                dataset.latest_decision_ms / 1_000, tz=timezone.utc
            ).isoformat().replace("+00:00", "Z"),
            "modelType": "candlestick_patch_attention_5m",
            "modelVersion": model_version,
            "architecture": "causal_raster_frozen_patch_self_attention_ridge_cpu_v1",
            "inputContract": {
                "version": VISION_INPUT_CONTRACT,
                "source": "closed_broker_m1_ohlcv",
                "contextLength": context,
                "horizon": horizon,
                "rasterShape": [3, 32, 64],
                "channels": ["signed_wick_body", "close_path", "tick_volume"],
                "patchShape": [8, 8],
                "encoder": "deterministic_patch_self_attention_plus_learned_ridge_head",
                "normalization": "past_context_only_price_range_and_volume_range",
                "gapPolicy": "exact_60_second_within_source_window_only",
                "crossWindowBridgeAllowed": False,
                "sampleStride": sample_stride,
                "split": partitions.lineage,
                "pointInTimeSafe": True,
                "featuresUsed": int(dataset.vision.shape[1]),
            },
            "artifactLineage": {
                "sourceChecksum": dataset.source_checksum,
                "lineageChecksum": lineage_checksum,
                "modelChecksum": architecture_checksum,
                "checksumAlgorithm": "sha256",
            },
            "trainingEvidence": {
                "samples": int(len(dataset.targets)),
                "sourceWindowCount": int(len(set(dataset.window_ids))),
                "imageRepresentationMaterializedPerSample": True,
                "baseline": "raw_causal_ohlcv_ridge",
                "baselineAlpha": baseline_alpha,
                "candidateAlpha": candidate_alpha,
                **evidence,
            },
            "portableArtifact": portable_artifact if not blockers else None,
            "prediction": prediction if not blockers else None,
            "probabilities": probabilities,
            "confidence": max(probabilities.values()),
            "expectedReturn": predicted_return,
            "transactionCostReturn": cost,
        }
    )
    return result


@dataclass(frozen=True)
class _VisionV2Dataset:
    baseline: np.ndarray
    images: np.ndarray
    labels: np.ndarray
    long_returns: np.ndarray
    short_returns: np.ndarray
    costs: np.ndarray
    sharp_episode_targets: np.ndarray
    decision_times: np.ndarray
    window_ids: np.ndarray
    latest_baseline: np.ndarray
    latest_image: np.ndarray
    latest_ohlcv: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    latest_sharp_episode: dict[str, Any] | None
    latest_decision_ms: int
    source_checksum: str
    supervision_checksum: str
    sharp_context_supplied: bool
    sharp_context_rows: int
    sharp_context_checksum: str | None
    sharp_context_validation: dict[str, Any]


@dataclass(frozen=True)
class _ValidatedSharpContext:
    by_key: dict[tuple[str, int], dict[str, Any]] | None
    blockers: list[str]
    checksum: str | None
    validation: dict[str, Any]


def _sharp_context_row_key_hash(row: Any, index: int) -> str:
    """Return a bounded, non-reversible diagnostic key; never expose raw rows."""
    if isinstance(row, dict):
        source = row.get("sourceWindowId")
        decision = row.get("decisionTimestamp")
        hint = {
            "index": index,
            "sourceWindowId": source[:160] if isinstance(source, str) else None,
            "decisionTimestamp": decision[:80] if isinstance(decision, str) else None,
        }
    else:
        hint = {"index": index, "sourceWindowId": None, "decisionTimestamp": None}
    return sha256(
        json.dumps(hint, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _sharp_context_validation(
    request: dict[str, Any], symbol: str, horizon: int,
) -> _ValidatedSharpContext:
    """Validate the signed envelope, then quarantine only a tiny malformed tail.

    The checksum is verified before any row is considered. Rows are never
    repaired or coerced. A bounded malformed minority may be omitted from the
    auxiliary sharp-episode target only; duplicate identities and systematic
    corruption remain hard failures. Every retained row is independently
    re-derived from OHLCV later in ``_vision_v2_dataset``.
    """
    context = request.get("sharpMoveContext")
    empty_validation = {
        "contractVersion": SHARP_CONTEXT_ROW_VALIDATION_CONTRACT,
        "contextSupplied": context is not None,
        "contextChecksumVerified": False,
        "suppliedRows": 0,
        "acceptedRows": 0,
        "quarantinedRows": 0,
        "quarantineLimit": 0,
        "quarantineApplied": False,
        "quarantineReasonCounts": {},
        "quarantineSampleKeyHashes": [],
        "rowCoercionAllowed": False,
        "duplicateIdentityAllowed": False,
        "retainedRowsRequireExactCausalRederivation": True,
        "executionAuthority": False,
    }
    if context is None:
        return _ValidatedSharpContext({}, [], None, empty_validation)
    if not isinstance(context, dict):
        return _ValidatedSharpContext(
            None, ["VISION_SHARP_CONTEXT_INVALID"], None, empty_validation
        )
    rows = context.get("rows")
    checksum_payload = {key: value for key, value in context.items() if key != "contextChecksum"}
    checksum = str(context.get("contextChecksum") or "")
    try:
        checksum_valid = _supervision_checksum(checksum_payload) == checksum
    except (TypeError, ValueError):
        checksum_valid = False
    if (
        context.get("contractVersion") != SHARP_EPISODE_CONTEXT_CONTRACT
        or context.get("contextChecksumContractVersion") != SHARP_EPISODE_CHECKSUM_CONTRACT
        or context.get("definitionVersion") != SHARP_EPISODE_DEFINITION
        or str(context.get("symbol") or "").strip().upper() != symbol
        or context.get("timeframe") != "M1"
        or context.get("pointInTimeSafe") is not True
        or context.get("maturedRowsOnly") is not True
        or context.get("researchOnly") is not True
        or context.get("executionAuthority") is not False
        or not isinstance(rows, list)
        or not checksum_valid
    ):
        return _ValidatedSharpContext(
            None,
            ["VISION_SHARP_CONTEXT_CONTRACT_OR_CHECKSUM_INVALID"],
            None,
            empty_validation,
        )
    supplied_rows = len(rows)
    quarantine_limit = (
        min(
            SHARP_CONTEXT_MAX_QUARANTINED_ROWS,
            max(1, int(np.ceil(supplied_rows * SHARP_CONTEXT_MAX_QUARANTINED_FRACTION))),
        )
        if supplied_rows else 0
    )
    numeric_fields = (
        "referenceAtr", "referenceVolumeMedian", "aggregateBodyAtr",
        "aggregateRangeAtr", "aggregateVolumeRatio", "displacementAtr",
        "efficiency", "preTrendAtr", "preCompressionRatio",
        "favorableExcursionAtr", "adverseExcursionAtr", "closeDisplacementAtr",
    )
    by_key: dict[tuple[str, int], dict[str, Any]] = {}
    observed_keys: set[tuple[str, int]] = set()
    reason_counts: dict[str, int] = {}
    sample_hashes: list[str] = []

    def quarantine(reason: str, row: Any, index: int) -> None:
        reason_counts[reason] = reason_counts.get(reason, 0) + 1
        if len(sample_hashes) < 8:
            sample_hashes.append(_sharp_context_row_key_hash(row, index))

    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            quarantine("ROW_NOT_OBJECT", row, index)
            continue
        raw_source_id = row.get("sourceWindowId")
        source_id = raw_source_id if isinstance(raw_source_id, str) else ""
        event_start = _parse_timestamp(row.get("eventStartTimestamp"))
        event_end = _parse_timestamp(row.get("eventEndTimestamp"))
        decision = _parse_timestamp(row.get("decisionTimestamp"))
        available = _parse_timestamp(row.get("availableAt"))
        maturity = _parse_timestamp(row.get("outcomeMaturityAt"))
        if (
            not source_id or source_id != source_id.strip()
            or event_start is None or event_end is None or decision is None
            or available != decision or decision != event_end + 60_000
            or maturity is None or maturity < decision + horizon * 60_000
            or event_start > event_end
        ):
            quarantine("IDENTITY_OR_TIMESTAMP_INVALID", row, index)
            continue
        key = (source_id, decision)
        if key in observed_keys:
            validation = {
                **empty_validation,
                "contextChecksumVerified": True,
                "suppliedRows": supplied_rows,
                "acceptedRows": len(by_key),
                "quarantinedRows": sum(reason_counts.values()),
                "quarantineLimit": quarantine_limit,
                "quarantineApplied": bool(reason_counts),
                "quarantineReasonCounts": dict(sorted(reason_counts.items())),
                "quarantineSampleKeyHashes": sample_hashes,
            }
            return _ValidatedSharpContext(
                None, ["VISION_SHARP_CONTEXT_DUPLICATE_IDENTITY"], checksum, validation
            )
        observed_keys.add(key)
        raw_consecutive = row.get("consecutiveBars")
        raw_numeric = [row.get(field) for field in numeric_fields]
        if (
            type(raw_consecutive) is not int
            or any(type(value) not in (int, float) for value in raw_numeric)
        ):
            quarantine("NUMERIC_FIELD_INVALID", row, index)
            continue
        consecutive = raw_consecutive
        numeric = {field: float(row[field]) for field in numeric_fields}
        # Efficiency is displacement divided by the sum of *intrabar* ranges.
        # A real inter-candle gap contributes to displacement but not that sum,
        # so values above one are valid and must not be silently clipped.
        if (
            row.get("direction") not in {"up", "down"}
            or row.get("outcome") not in SHARP_EPISODE_OUTCOMES
            or row.get("firstPassage") not in {"continuation", "reversal", "ambiguous", "neither"}
            or not 2 <= consecutive <= 5
            or type(row.get("breakoutPrior20")) is not bool
            or any(not np.isfinite(value) for value in numeric.values())
            or numeric["referenceAtr"] <= 0 or numeric["referenceVolumeMedian"] < 0
            or numeric["aggregateBodyAtr"] < 0 or numeric["aggregateRangeAtr"] < 0
            or numeric["aggregateVolumeRatio"] < 0 or numeric["displacementAtr"] < 0
            or numeric["efficiency"] < 0
            or numeric["favorableExcursionAtr"] < 0 or numeric["adverseExcursionAtr"] < 0
        ):
            quarantine("ENUM_OR_RANGE_INVALID", row, index)
            continue
        by_key[key] = row

    quarantined_rows = sum(reason_counts.values())
    validation = {
        **empty_validation,
        "contextChecksumVerified": True,
        "suppliedRows": supplied_rows,
        "acceptedRows": len(by_key),
        "quarantinedRows": quarantined_rows,
        "quarantineLimit": quarantine_limit,
        "quarantineApplied": quarantined_rows > 0,
        "quarantineReasonCounts": dict(sorted(reason_counts.items())),
        "quarantineSampleKeyHashes": sample_hashes,
    }
    if quarantined_rows > quarantine_limit:
        return _ValidatedSharpContext(
            None,
            ["VISION_SHARP_CONTEXT_QUARANTINE_LIMIT_EXCEEDED"],
            checksum,
            validation,
        )
    if supplied_rows and not by_key:
        return _ValidatedSharpContext(
            None, ["VISION_SHARP_CONTEXT_NO_VALID_ROWS"], checksum, validation
        )
    return _ValidatedSharpContext(by_key, [], checksum, validation)


def _sharp_context_by_key(
    request: dict[str, Any], symbol: str, horizon: int,
) -> tuple[dict[tuple[str, int], dict[str, Any]] | None, list[str], str | None]:
    validated = _sharp_context_validation(request, symbol, horizon)
    return validated.by_key, validated.blockers, validated.checksum


def _close_enough(left: Any, right: Any) -> bool:
    try:
        first, second = float(left), float(right)
    except (TypeError, ValueError):
        return False
    return bool(np.isclose(first, second, rtol=2e-6, atol=1e-10))


def _vision_v2_dataset(
    request: dict[str, Any], context: int, horizon: int
) -> tuple[_VisionV2Dataset | None, list[str]]:
    supervision = request.get("supervision")
    symbol = str(request.get("symbol") or "").strip().upper()
    if not isinstance(supervision, dict):
        return None, ["VISION_EXACT_UNIFIED_SUPERVISION_UNAVAILABLE"]
    rows = supervision.get("rows")
    if (
        supervision.get("contractVersion") != VISION_SUPERVISION_CONTRACT
        or supervision.get("supervisionChecksumContractVersion") != VISION_SUPERVISION_CHECKSUM_CONTRACT
        or supervision.get("trainingScopeContract") != "single-symbol-supervised-v1"
        or str(supervision.get("trainingSymbol") or "").upper() != symbol
        or supervision.get("stateVersion") != "unified-market-v7"
        or supervision.get("featureSetVersion") != "unified-market-v7"
        or int(supervision.get("featureCount") or 0) != 242
        or supervision.get("maturedRowsOnly") is not True
        or int(supervision.get("horizonMinutes") or 0) != horizon
        or not isinstance(rows, list)
        or not rows
    ):
        return None, ["VISION_EXACT_UNIFIED_SUPERVISION_CONTRACT_INVALID"]
    checksum_payload = {key: value for key, value in supervision.items() if key != "supervisionChecksum"}
    if _supervision_checksum(checksum_payload) != str(supervision.get("supervisionChecksum") or ""):
        return None, ["VISION_EXACT_UNIFIED_SUPERVISION_CHECKSUM_INVALID"]
    by_key: dict[tuple[str, int], dict[str, Any]] = {}
    for raw in rows:
        if not isinstance(raw, dict):
            return None, ["VISION_EXACT_UNIFIED_SUPERVISION_ROW_INVALID"]
        window_id = str(raw.get("sourceWindowId") or "")
        decision_ms = _parse_timestamp(raw.get("decisionTimestamp"))
        maturity_ms = _parse_timestamp(raw.get("labelMaturityAt"))
        label = raw.get("labelDirection")
        numeric_fields = [
            raw.get("longReturn"), raw.get("shortReturn"), raw.get("transactionCost"),
            raw.get("riskDistance"), raw.get("targetDistance"), raw.get("minimumRiskReward"),
        ]
        try:
            numeric = [float(value) for value in numeric_fields]
        except (TypeError, ValueError):
            return None, ["VISION_EXACT_UNIFIED_SUPERVISION_ROW_INVALID"]
        key = (window_id, int(decision_ms or -1))
        if (
            not window_id or decision_ms is None or maturity_ms is None
            or maturity_ms < decision_ms + horizon * 60_000
            or label not in (-1, 0, 1)
            or not np.all(np.isfinite(numeric))
            or numeric[2] < 0 or numeric[3] <= 0 or numeric[4] <= 0 or numeric[5] < 1
            or key in by_key
        ):
            return None, ["VISION_EXACT_UNIFIED_SUPERVISION_ROW_INVALID"]
        by_key[key] = raw

    sharp_validation = _sharp_context_validation(request, symbol, horizon)
    sharp_by_key = sharp_validation.by_key
    if sharp_by_key is None:
        return None, sharp_validation.blockers
    sharp_checksum = sharp_validation.checksum

    raw_windows = request.get("historicalWindows")
    if not isinstance(raw_windows, list):
        return None, ["VISION_CAUSAL_RASTER_WINDOWS_INSUFFICIENT"]
    baseline: list[np.ndarray] = []
    images: list[np.ndarray] = []
    labels: list[int] = []
    long_returns: list[float] = []
    short_returns: list[float] = []
    costs: list[float] = []
    sharp_episode_targets: list[int] = []
    decision_times: list[int] = []
    window_ids: list[str] = []
    canonical_sources: list[dict[str, Any]] = []
    latest: tuple[
        int, np.ndarray, np.ndarray, tuple[np.ndarray, ...], dict[str, Any] | None
    ] | None = None
    seen_decisions: set[int] = set()
    joined_sharp_keys: set[tuple[str, int]] = set()
    sample_stride = max(1, min(15, int(request.get("sampleStride") or 1)))
    for number, raw_window in enumerate(raw_windows):
        if not isinstance(raw_window, dict):
            continue
        parsed = _valid_ohlcv_window(raw_window)
        if parsed is None:
            continue
        times, opens, highs, lows, closes, volumes = parsed
        identifier = str(raw_window.get("sourceWindowId") or f"window-{number}")
        exact = np.diff(times) == 60_000
        for decision_index in range(context - 1, len(times)):
            start = decision_index - context + 1
            if not np.all(exact[start:decision_index]):
                continue
            decision_ms = int(times[decision_index] + 60_000)
            sharp_row = sharp_by_key.get((identifier, decision_ms))
            if (
                (decision_index - (context - 1)) % sample_stride != 0
                and sharp_row is None
            ):
                continue
            supervision_row = by_key.get((identifier, decision_ms))
            if supervision_row is None:
                continue
            if decision_ms in seen_decisions:
                return None, ["VISION_DUPLICATE_OR_OVERLAPPING_DECISION_CLOCK"]
            seen_decisions.add(decision_ms)
            selected = slice(start, decision_index + 1)
            sharp_features, sharp_descriptor = sharp_episode_features(
                opens[selected], highs[selected], lows[selected], closes[selected], volumes[selected]
            )
            baseline.append(np.concatenate((_baseline_candle_features(
                opens[selected], highs[selected], lows[selected], closes[selected], volumes[selected]
            ), sharp_features)))
            images.append(_render_candles(
                opens[selected], highs[selected], lows[selected], closes[selected], volumes[selected]
            ))
            labels.append(int(supervision_row["labelDirection"]))
            long_returns.append(float(supervision_row["longReturn"]))
            short_returns.append(float(supervision_row["shortReturn"]))
            costs.append(float(supervision_row["transactionCost"]))
            sharp_target = -1
            if sharp_row is not None:
                if sharp_descriptor is None or decision_index + horizon >= len(times):
                    return None, ["VISION_SHARP_CONTEXT_OHLCV_JOIN_INVALID"]
                descriptor_numeric = (
                    "referenceAtr", "referenceVolumeMedian", "aggregateBodyAtr",
                    "aggregateRangeAtr", "aggregateVolumeRatio", "displacementAtr",
                    "efficiency", "preTrendAtr", "preCompressionRatio",
                )
                event_start_index = start + int(sharp_descriptor["eventStartIndex"])
                if (
                    _parse_timestamp(sharp_row.get("eventStartTimestamp")) != int(times[event_start_index])
                    or _parse_timestamp(sharp_row.get("eventEndTimestamp")) != int(times[decision_index])
                    or sharp_row.get("direction") != sharp_descriptor["direction"]
                    or int(sharp_row.get("consecutiveBars")) != int(sharp_descriptor["consecutiveBars"])
                    or bool(sharp_row.get("breakoutPrior20")) != bool(sharp_descriptor["breakoutPrior20"])
                    or any(not _close_enough(sharp_row.get(field), sharp_descriptor[field]) for field in descriptor_numeric)
                ):
                    return None, ["VISION_SHARP_CONTEXT_CAUSAL_DESCRIPTOR_MISMATCH"]
                future = slice(decision_index + 1, decision_index + horizon + 1)
                derived_outcome = sharp_episode_outcome(
                    sharp_descriptor, float(closes[decision_index]),
                    highs[future], lows[future], closes[future],
                )
                outcome_numeric = (
                    "favorableExcursionAtr", "adverseExcursionAtr", "closeDisplacementAtr",
                )
                if (
                    sharp_row.get("outcome") != derived_outcome["outcome"]
                    or sharp_row.get("firstPassage") != derived_outcome["firstPassage"]
                    or any(not _close_enough(sharp_row.get(field), derived_outcome[field]) for field in outcome_numeric)
                ):
                    return None, ["VISION_SHARP_CONTEXT_MATURE_OUTCOME_MISMATCH"]
                sharp_target = SHARP_EPISODE_OUTCOMES.index(str(sharp_row["outcome"]))
                joined_sharp_keys.add((identifier, decision_ms))
            sharp_episode_targets.append(sharp_target)
            decision_times.append(decision_ms)
            window_ids.append(identifier)
        if len(times) >= context and np.all(exact[-(context - 1):]):
            selected = slice(len(times) - context, len(times))
            latest_sharp_features, latest_sharp_descriptor = sharp_episode_features(
                opens[selected], highs[selected], lows[selected], closes[selected], volumes[selected]
            )
            latest_value = (
                int(times[-1] + 60_000),
                np.concatenate((_baseline_candle_features(
                    opens[selected], highs[selected], lows[selected], closes[selected], volumes[selected]
                ), latest_sharp_features)),
                _render_candles(
                    opens[selected], highs[selected], lows[selected], closes[selected], volumes[selected]
                ),
                (opens[selected], highs[selected], lows[selected], closes[selected], volumes[selected]),
                latest_sharp_descriptor,
            )
            if latest is None or latest_value[0] > latest[0]:
                latest = latest_value
        canonical_sources.append({
            "sourceWindowId": identifier,
            "timestamps": [int(value) for value in times],
            "ohlcvHash": sha256(np.ascontiguousarray(
                np.column_stack((opens, highs, lows, closes, volumes))
            ).tobytes()).hexdigest(),
        })
    if not baseline or latest is None:
        return None, ["VISION_EXACT_SUPERVISION_OHLCV_JOIN_INSUFFICIENT"]
    if sharp_by_key and joined_sharp_keys != set(sharp_by_key):
        return None, ["VISION_SHARP_CONTEXT_EXACT_JOIN_INCOMPLETE"]
    return _VisionV2Dataset(
        baseline=np.asarray(baseline, dtype=np.float64),
        images=np.asarray(images, dtype=np.float32),
        labels=np.asarray(labels, dtype=np.int64),
        long_returns=np.asarray(long_returns, dtype=np.float64),
        short_returns=np.asarray(short_returns, dtype=np.float64),
        costs=np.asarray(costs, dtype=np.float64),
        sharp_episode_targets=np.asarray(sharp_episode_targets, dtype=np.int64),
        decision_times=np.asarray(decision_times, dtype=np.int64),
        window_ids=np.asarray(window_ids, dtype=object),
        latest_baseline=latest[1], latest_image=latest[2],
        latest_ohlcv=latest[3], latest_sharp_episode=latest[4], latest_decision_ms=latest[0],
        source_checksum=_canonical_hash(canonical_sources),
        supervision_checksum=str(supervision["supervisionChecksum"]),
        sharp_context_supplied=request.get("sharpMoveContext") is not None,
        sharp_context_rows=len(sharp_by_key),
        sharp_context_checksum=sharp_checksum,
        sharp_context_validation=sharp_validation.validation,
    ), []


def _directional_evidence(
    candidate_probabilities: np.ndarray,
    baseline_probabilities: np.ndarray,
    labels: np.ndarray,
    long_returns: np.ndarray,
    short_returns: np.ndarray,
    costs: np.ndarray,
    seed: int,
) -> dict[str, Any]:
    def economics(probabilities: np.ndarray, cost_multiplier: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        action = np.argmax(probabilities, axis=1) - 1
        gross = np.where(action > 0, long_returns, np.where(action < 0, short_returns, 0.0))
        return action, gross - (action != 0).astype(np.float64) * costs * cost_multiplier
    candidate_action, candidate_return = economics(candidate_probabilities)
    baseline_action, baseline_return = economics(baseline_probabilities)
    _, candidate_stress = economics(candidate_probabilities, 1.5)
    _, baseline_stress = economics(baseline_probabilities, 1.5)
    active = candidate_action != 0
    baseline_active = baseline_action != 0
    differences = candidate_return - baseline_return
    lower = _paired_block_lower(differences, seed)
    gross_profit = float(candidate_return[candidate_return > 0].sum())
    gross_loss = float(-candidate_return[candidate_return < 0].sum())
    return {
        "candidateNetReturn": float(candidate_return.sum()),
        "baselineNetReturn": float(baseline_return.sum()),
        "netReturnDifference": float(differences.sum()),
        "candidateStressNetReturn": float(candidate_stress.sum()),
        "baselineStressNetReturn": float(baseline_stress.sum()),
        "stressNetReturnDifference": float((candidate_stress - baseline_stress).sum()),
        "candidateActivePredictions": int(active.sum()),
        "baselineActivePredictions": int(baseline_active.sum()),
        "candidateDirectionalHitRate": float(np.mean(candidate_action[active] == labels[active])) if active.any() else 0.0,
        "candidateProfitFactor": gross_profit / max(gross_loss, 1e-12),
        "pairedBlockBootstrap90CiLower": lower,
        "incrementalValueProven": bool(
            active.sum() >= 24
            and candidate_return.sum() > 0
            and differences.sum() > 0
            and (candidate_stress - baseline_stress).sum() > 0
            and lower > 0
        ),
    }


def _baseline_probabilities(
    train_x: np.ndarray, train_y: np.ndarray, evaluate_x: np.ndarray
) -> np.ndarray:
    from sklearn.linear_model import LogisticRegression
    observed = sorted(set(int(value) for value in train_y))
    if observed != [-1, 0, 1]:
        return np.tile(np.asarray([0.0, 1.0, 0.0]), (len(evaluate_x), 1))
    model = LogisticRegression(C=0.5, class_weight="balanced", max_iter=400, random_state=43)
    model.fit(train_x, train_y)
    probabilities = np.zeros((len(evaluate_x), 3), dtype=np.float64)
    predicted_probabilities = model.predict_proba(evaluate_x)
    for source_index, label in enumerate(model.classes_):
        probabilities[:, int(label) + 1] = predicted_probabilities[:, source_index]
    return probabilities


def _sharp_episode_research_evidence(
    probabilities: np.ndarray | None,
    targets: np.ndarray,
    partitions: _Partitions,
    seed: int,
) -> dict[str, Any]:
    train_targets = targets[partitions.train]
    train_targets = train_targets[train_targets >= 0]
    train_counts = np.bincount(train_targets, minlength=4)
    baseline_label = int(np.argmax(train_counts)) if len(train_targets) else None

    def summarize(indices: np.ndarray, bootstrap_seed: int) -> dict[str, Any]:
        selected = indices[targets[indices] >= 0]
        counts = np.bincount(targets[selected], minlength=4)
        observed_classes = int(np.count_nonzero(counts))
        chance_balanced_accuracy = (
            1.0 / observed_classes if observed_classes else None
        )
        result: dict[str, Any] = {
            "samples": int(len(selected)),
            "classCounts": {
                label: int(counts[index])
                for index, label in enumerate(SHARP_EPISODE_OUTCOMES)
            },
            "observedClassCount": observed_classes,
            "allOutcomeClassesObserved": observed_classes == len(SHARP_EPISODE_OUTCOMES),
            "accuracy": None,
            "balancedAccuracy": None,
            "chanceBalancedAccuracy": chance_balanced_accuracy,
            "requiredBalancedAccuracy": (
                max(0.30, chance_balanced_accuracy + 0.05)
                if chance_balanced_accuracy is not None else None
            ),
            "majorityBaselineAccuracy": (
                float(np.max(counts) / len(selected)) if len(selected) else None
            ),
            "baselineContract": "train-majority-class-balanced-accuracy-v1",
            "baselineClass": (
                SHARP_EPISODE_OUTCOMES[baseline_label]
                if baseline_label is not None else None
            ),
            "baselineBalancedAccuracy": None,
            "balancedAccuracyLiftOverBaseline": None,
            "pairedBlockBootstrap90CiLowerLiftOverBaseline": None,
            "confusionMatrix": None,
        }
        if probabilities is None or not len(selected):
            return result
        predicted = np.argmax(probabilities[selected], axis=1)
        actual = targets[selected]
        recalls = [
            float(np.mean(predicted[actual == label] == label))
            for label in range(4) if np.any(actual == label)
        ]
        confusion = np.zeros((4, 4), dtype=np.int64)
        for observed, estimate in zip(actual, predicted):
            confusion[int(observed), int(estimate)] += 1
        baseline_predicted = np.full(
            len(actual), baseline_label if baseline_label is not None else -1,
            dtype=np.int64,
        )
        if baseline_label is None:
            baseline_correct = np.zeros(len(actual), dtype=np.float64)
        else:
            baseline_correct = (baseline_predicted == actual).astype(np.float64)
        candidate_correct = (predicted == actual).astype(np.float64)
        sample_weights = np.asarray(
            [
                len(actual) / (observed_classes * counts[int(label)])
                for label in actual
            ],
            dtype=np.float64,
        )
        paired_differences = (candidate_correct - baseline_correct) * sample_weights
        baseline_recalls = [
            float(np.mean(baseline_predicted[actual == label] == label))
            for label in range(4) if np.any(actual == label)
        ]
        balanced_accuracy = float(np.mean(recalls))
        baseline_balanced_accuracy = float(np.mean(baseline_recalls))
        bootstrap_lower = _paired_block_lower(paired_differences, bootstrap_seed)
        result.update({
            "accuracy": float(np.mean(predicted == actual)),
            "balancedAccuracy": balanced_accuracy,
            "baselineBalancedAccuracy": baseline_balanced_accuracy,
            "balancedAccuracyLiftOverBaseline": (
                balanced_accuracy - baseline_balanced_accuracy
            ),
            "pairedBlockBootstrap90CiLowerLiftOverBaseline": (
                bootstrap_lower if np.isfinite(bootstrap_lower) else None
            ),
            "confusionMatrix": confusion.tolist(),
        })
        return result

    train = summarize(partitions.train, seed + 101)
    validation = summarize(partitions.validation, seed + 211)
    locked = summarize(partitions.locked_oos, seed + 307)
    validation_balanced = validation["balancedAccuracy"]
    locked_balanced = locked["balancedAccuracy"]
    validation_required = validation["requiredBalancedAccuracy"]
    locked_required = locked["requiredBalancedAccuracy"]
    validation_lower = validation["pairedBlockBootstrap90CiLowerLiftOverBaseline"]
    locked_lower = locked["pairedBlockBootstrap90CiLowerLiftOverBaseline"]
    proven = bool(
        probabilities is not None
        and validation["samples"] >= 64 and locked["samples"] >= 64
        and validation["observedClassCount"] >= 3
        and locked["observedClassCount"] >= 3
        and validation_balanced is not None and validation_required is not None
        and locked_balanced is not None and locked_required is not None
        and validation_balanced > validation_required
        and locked_balanced > locked_required
        and validation_lower is not None and validation_lower > 0
        and locked_lower is not None and locked_lower > 0
    )
    return {
        "contractVersion": SHARP_EPISODE_CONTEXT_CONTRACT,
        "definitionVersion": SHARP_EPISODE_DEFINITION,
        "outcomeLabels": list(SHARP_EPISODE_OUTCOMES),
        "outcomeFieldsAreTargetOnly": True,
        "historicalOutcomesUsedAsCurrentInputs": False,
        "train": train,
        "validation": validation,
        "lockedOos": locked,
        "proofGate": sharp_episode_proof_contract(),
        "classificationValueProven": proven,
        "executionAuthority": False,
        "effectiveDecisionWeight": 0.0,
    }


def run_candlestick_vision(request: dict[str, Any]) -> dict[str, Any]:
    """Fit a real trainable Tiny-ViT only with exact Unified supervision."""
    algorithm = "candlestick_vision"
    symbol = str(request.get("symbol") or "").strip().upper()
    context = int(request.get("contextLength") or 64)
    horizon = int(request.get("horizon") or 5)
    seed = int(request.get("seed") or 42)
    sample_stride = max(1, min(15, int(request.get("sampleStride") or 1)))
    if not symbol or context != 64 or horizon != 5:
        result = _base(algorithm, "blocked", ["VISION_REQUEST_INVALID"])
        result["symbol"] = symbol or None
        return result
    dataset, dataset_blockers = _vision_v2_dataset(request, context, horizon)
    if dataset is None:
        result = _base(algorithm, "blocked", dataset_blockers)
        result.update({"symbol": symbol, "modelType": "candlestick_tiny_vit_5m"})
        return result
    partitions = _purged_partitions(dataset.decision_times, dataset.window_ids, context + horizon)
    if partitions is None:
        result = _base(algorithm, "blocked", ["VISION_PURGED_PARTITIONS_OR_LOCKED_OOS_TOO_SMALL"])
        result.update({
            "symbol": symbol, "modelType": "candlestick_tiny_vit_5m",
            "trainingEvidence": {"samples": int(len(dataset.labels)), "sourceWindowCount": int(len(set(dataset.window_ids)))},
        })
        return result

    weights, candidate_all, attention_all, fit = train_tiny_vit(
        dataset.images, dataset.baseline, dataset.labels,
        dataset.long_returns, dataset.short_returns, dataset.costs,
        partitions.train, partitions.validation, seed=seed,
        epochs=max(8, min(36, int(request.get("epochs") or 18))),
        sharp_episode_targets=dataset.sharp_episode_targets,
    )
    sharp_episode_all = numpy_sharp_episode_forward(
        dataset.images, dataset.baseline, {"weights": weights}
    )
    sharp_research = _sharp_episode_research_evidence(
        sharp_episode_all, dataset.sharp_episode_targets, partitions, seed
    )
    baseline_validation = _baseline_probabilities(
        dataset.baseline[partitions.train], dataset.labels[partitions.train],
        dataset.baseline[partitions.validation],
    )
    baseline_locked = _baseline_probabilities(
        dataset.baseline[partitions.train], dataset.labels[partitions.train],
        dataset.baseline[partitions.locked_oos],
    )
    validation_evidence = _directional_evidence(
        candidate_all[partitions.validation], baseline_validation,
        dataset.labels[partitions.validation], dataset.long_returns[partitions.validation],
        dataset.short_returns[partitions.validation], dataset.costs[partitions.validation], seed,
    )
    locked_evidence = _directional_evidence(
        candidate_all[partitions.locked_oos], baseline_locked,
        dataset.labels[partitions.locked_oos], dataset.long_returns[partitions.locked_oos],
        dataset.short_returns[partitions.locked_oos], dataset.costs[partitions.locked_oos], seed + 1,
    )
    latest_probabilities, latest_attention = vision_numpy_forward(
        dataset.latest_image[None, ...], dataset.latest_baseline[None, :], {"weights": weights}
    )
    latest_sharp_probabilities = numpy_sharp_episode_forward(
        dataset.latest_image[None, ...], dataset.latest_baseline[None, :], {"weights": weights}
    )
    class_expected_returns = []
    for label in (-1, 0, 1):
        selected = dataset.labels[partitions.train] == label
        realized = np.where(
            label > 0, dataset.long_returns[partitions.train],
            np.where(label < 0, dataset.short_returns[partitions.train], 0.0),
        ) - (label != 0) * dataset.costs[partitions.train]
        class_expected_returns.append(float(np.mean(realized[selected])) if selected.any() else 0.0)
    portable_core: dict[str, Any] = {
        "contractVersion": VISION_V2_ARTIFACT_CONTRACT,
        "algorithm": algorithm,
        "symbol": symbol,
        "contextLength": context,
        "horizon": horizon,
        "sampleStride": sample_stride,
        "architecture": "causal_trainable_tiny_vit_sharp_episode_multitask_v3",
        "weights": weights,
        "rawFeatureCount": int(dataset.baseline.shape[1]),
        "sharpEpisodeFeatureContractVersion": SHARP_EPISODE_FEATURE_CONTRACT,
        "sharpEpisodeFeatureNames": list(SHARP_EPISODE_FEATURE_NAMES),
        "sharpEpisodeOutcomeHead": {
            "enabled": latest_sharp_probabilities is not None,
            "labels": list(SHARP_EPISODE_OUTCOMES),
            "contextContractVersion": SHARP_EPISODE_CONTEXT_CONTRACT,
            "definitionVersion": SHARP_EPISODE_DEFINITION,
            "proofContract": sharp_episode_proof_contract(),
            "classificationValueProven": bool(
                sharp_research["classificationValueProven"]
            ),
            "outcomeFieldsAreTargetOnly": True,
            "promotionAuthority": False,
            "executionAuthority": False,
        },
        "classExpectedReturns": class_expected_returns,
        "supervisionContractVersion": VISION_SUPERVISION_CONTRACT,
        "supervisionChecksum": dataset.supervision_checksum,
    }
    model_checksum = vision_portable_checksum(portable_core)
    model_version = f"candlestick-tiny-vit-v2-{model_checksum[:16]}"
    artifact_payload = {**portable_core, "modelChecksum": model_checksum, "modelVersion": model_version}
    portable_artifact = {**artifact_payload, "artifactChecksum": _canonical_hash(artifact_payload)}
    blockers: list[str] = []
    if not validation_evidence["incrementalValueProven"]:
        blockers.append("VISION_VALIDATION_INCREMENTAL_VALUE_NOT_PROVEN")
    if not locked_evidence["incrementalValueProven"]:
        blockers.append("VISION_OOS_INCREMENTAL_VALUE_NOT_PROVEN")
    blockers.extend(_freshness_blockers(dataset.latest_decision_ms, request))
    status = "blocked" if blockers else "predicted"
    current_probability = latest_probabilities[0]
    probabilities = {"-1": float(current_probability[0]), "0": float(current_probability[1]), "1": float(current_probability[2])}
    prediction = int(np.argmax(current_probability) - 1)
    expected_return = float(current_probability @ np.asarray(class_expected_returns))
    opens, highs, lows, closes, _ = dataset.latest_ohlcv
    current_sharp_descriptor = (
        {
            key: value for key, value in dataset.latest_sharp_episode.items()
            if key not in {"eventStartIndex", "eventEndIndex"}
        }
        if dataset.latest_sharp_episode is not None else None
    )
    current_sharp_probabilities = (
        {
            label: float(latest_sharp_probabilities[0, index])
            for index, label in enumerate(SHARP_EPISODE_OUTCOMES)
        }
        if current_sharp_descriptor is not None and latest_sharp_probabilities is not None
        else None
    )
    interpretability = {
        "contractVersion": "candlestick-vision-explanation-v1",
        "causalExplanationOnly": True,
        "promotionAuthority": False,
        "namedPatterns": named_candlestick_patterns(opens, highs, lows, closes),
        "patchImportance": latest_attention[0].tolist(),
        "timeBlockImportance": latest_attention[0].reshape(4, 8).sum(axis=0).tolist(),
        "mostAttendedTimeBlock": int(np.argmax(latest_attention[0].reshape(4, 8).sum(axis=0))),
        "sharpEpisodeResearch": {
            "contractVersion": SHARP_EPISODE_CONTEXT_CONTRACT,
            "definitionVersion": SHARP_EPISODE_DEFINITION,
            "status": "active_episode" if current_sharp_descriptor is not None else "no_active_episode",
            "currentCausalDescriptor": current_sharp_descriptor,
            "outcomeProbabilities": current_sharp_probabilities,
            "proofContract": sharp_episode_proof_contract(),
            "classificationValueProven": bool(
                sharp_research["classificationValueProven"]
            ),
            "unprovenResearchProbability": bool(
                current_sharp_probabilities is not None
                and not sharp_research["classificationValueProven"]
            ),
            "outcomeFieldsAreTargetOnly": True,
            "historicalOutcomesUsedAtInference": False,
            "participantIntentClaimed": False,
            "promotionAuthority": False,
            "executionAuthority": False,
        },
    }
    result = _base(algorithm, status, blockers)
    result.update({
        "symbol": symbol, "timeframe": "M1", "horizon": "5m",
        "timestamp": datetime.fromtimestamp(dataset.latest_decision_ms / 1_000, tz=timezone.utc).isoformat().replace("+00:00", "Z"),
        "modelType": "candlestick_tiny_vit_5m", "modelVersion": model_version,
        "architecture": "causal_trainable_tiny_vit_sharp_episode_multitask_v3",
        "inputContract": {
            "version": VISION_V2_INPUT_CONTRACT, "source": "closed_broker_m1_ohlcv_plus_exact_unified_supervision",
            "contextLength": 64, "horizon": 5, "rasterShape": [3, 32, 64], "patchShape": [8, 8],
            "encoder": "trainable_patch_projection_self_attention_feed_forward_plus_raw_residual",
            "gapPolicy": "exact_60_second_within_non_overlapping_source_window_only",
            "crossWindowBridgeAllowed": False, "pointInTimeSafe": True,
            "supervisionContractVersion": VISION_SUPERVISION_CONTRACT,
            "sharpEpisodeContextContractVersion": SHARP_EPISODE_CONTEXT_CONTRACT,
            "sharpEpisodeRowValidationContractVersion": SHARP_CONTEXT_ROW_VALIDATION_CONTRACT,
            "sharpEpisodeFeatureContractVersion": SHARP_EPISODE_FEATURE_CONTRACT,
            "sharpEpisodeDefinitionVersion": SHARP_EPISODE_DEFINITION,
            "sharpEpisodeOutcomeFieldsAreTargetOnly": True,
            "split": partitions.lineage,
        },
        "artifactLineage": {
            "sourceChecksum": dataset.source_checksum, "supervisionChecksum": dataset.supervision_checksum,
            "sharpContextChecksum": dataset.sharp_context_checksum,
            "modelChecksum": model_checksum, "checksumAlgorithm": "sha256",
        },
        "trainingEvidence": {
            "samples": int(len(dataset.labels)), "sourceWindowCount": int(len(set(dataset.window_ids))),
            "lockedOosSamples": int(len(partitions.locked_oos)), "validationSamples": int(len(partitions.validation)),
            "imageRepresentationMaterializedPerSample": True,
            "baseline": "raw_causal_ohlcv_multinomial_logistic",
            "trainablePatchProjection": True, "trainableSelfAttention": True,
            "supervision": "exact_cost_adjusted_first_passage_next_open",
            "sharpEpisodeContextSupplied": dataset.sharp_context_supplied,
            "sharpEpisodeContextRows": dataset.sharp_context_rows,
            "sharpEpisodeContextValidation": dataset.sharp_context_validation,
            "sharpEpisodeJoinedSamples": int(np.sum(dataset.sharp_episode_targets >= 0)),
            "sharpEpisodeResearch": sharp_research,
            "validationNetReturnDifference": validation_evidence["netReturnDifference"],
            "lockedOosNetReturnDifference": locked_evidence["netReturnDifference"],
            "pairedBlockBootstrap90CiLower": locked_evidence["pairedBlockBootstrap90CiLower"],
            "lockedOosCandidateNetReturn": locked_evidence["candidateNetReturn"],
            "lockedOosBaselineNetReturn": locked_evidence["baselineNetReturn"],
            "lockedOosCandidateActivePredictions": locked_evidence["candidateActivePredictions"],
            "lockedOosCandidateDirectionalHitRate": locked_evidence["candidateDirectionalHitRate"],
            "lockedOosCandidateProfitFactor": locked_evidence["candidateProfitFactor"],
            "lockedOosStressNetReturnDifference": locked_evidence["stressNetReturnDifference"],
            "incrementalValueProven": bool(validation_evidence["incrementalValueProven"] and locked_evidence["incrementalValueProven"]),
            "fit": fit,
        },
        "interpretability": interpretability,
        "portableArtifact": portable_artifact if not blockers else None,
        "prediction": prediction if not blockers else None,
        "probabilities": probabilities, "confidence": max(probabilities.values()),
        "expectedReturn": expected_return,
        "transactionCostReturn": float(request.get("transactionCostReturn") or 0.0),
    })
    return result
