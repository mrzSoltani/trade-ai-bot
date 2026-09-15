"""A bounded CPU diffusion-scenario baseline for causal M1 returns.

This is deliberately a research baseline, not an order model.  It implements
the forward/reverse DDPM equations with a conditional multi-output ridge
denoiser.  Every target scaler is estimated from that sample's *past* context,
and evaluation uses a purged chronological locked holdout.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from typing import Any

import numpy as np


CONTRACT_VERSION = "specialist-shadow-v1"
DIFFUSION_CONTRACT = "causal-return-ridge-ddpm-dual-timescale-v2"
MODEL_TYPE = "diffusion_scenario_5m"
PORTABLE_ARTIFACT_CONTRACT = "diffusion-portable-ridge-ddpm-v1"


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
    return int(parsed.timestamp() * 1000)


@dataclass(frozen=True)
class _Dataset:
    contexts: np.ndarray
    targets: np.ndarray
    scales: np.ndarray
    decision_times: np.ndarray
    latest_context: np.ndarray
    latest_scale: float
    latest_decision_ms: int
    train_end_ms: int


def _causal_dataset(
    timestamps: list[Any],
    closes: list[Any],
    context_length: int,
    horizon: int,
) -> _Dataset | None:
    if len(timestamps) != len(closes) or len(closes) < context_length + horizon + 2:
        return None
    parsed_times = [_parse_timestamp(value) for value in timestamps]
    try:
        prices = np.asarray(closes, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if any(value is None for value in parsed_times):
        return None
    times = np.asarray(parsed_times, dtype=np.int64)
    if (
        not np.all(np.isfinite(prices))
        or np.any(prices <= 0)
        or np.any(np.diff(times) <= 0)
    ):
        return None

    returns = np.diff(np.log(prices))
    # A window may not bridge a weekend, outage, or missing M1 bar.  The
    # decision and its entire future label path must belong to one exact
    # 60-second segment.
    exact_step = np.diff(times) == 60_000
    contexts: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    scales: list[float] = []
    decisions: list[int] = []
    for decision_index in range(context_length, len(returns) - horizon + 1):
        first_price_index = decision_index - context_length
        final_price_index = decision_index + horizon
        if not np.all(exact_step[first_price_index:final_price_index]):
            continue
        context = returns[decision_index - context_length:decision_index]
        target = returns[decision_index:decision_index + horizon]
        # The center/scale depend only on the context available at decision.
        center = float(np.median(context))
        mad = float(np.median(np.abs(context - center))) * 1.4826
        standard = float(np.std(context))
        scale = max(mad, standard * 0.35, 1e-7)
        contexts.append(np.clip((context - center) / scale, -10.0, 10.0))
        targets.append(np.clip(target / scale, -16.0, 16.0))
        scales.append(scale)
        decisions.append(int(times[decision_index + 1]))

    if len(contexts) < 96:
        return None

    # Latest inference also fails closed on an incomplete local sequence.
    if not np.all(exact_step[-context_length:]):
        return None
    latest_raw = returns[-context_length:]
    latest_center = float(np.median(latest_raw))
    latest_mad = float(np.median(np.abs(latest_raw - latest_center))) * 1.4826
    latest_std = float(np.std(latest_raw))
    latest_scale = max(latest_mad, latest_std * 0.35, 1e-7)
    latest_context = np.clip(
        (latest_raw - latest_center) / latest_scale,
        -10.0,
        10.0,
    )
    return _Dataset(
        contexts=np.asarray(contexts, dtype=np.float64),
        targets=np.asarray(targets, dtype=np.float64),
        scales=np.asarray(scales, dtype=np.float64),
        decision_times=np.asarray(decisions, dtype=np.int64),
        latest_context=latest_context,
        latest_scale=latest_scale,
        latest_decision_ms=int(times[-1] + 60_000),
        train_end_ms=int(decisions[max(0, int(len(decisions) * 0.60) - 1)]),
    )


def _causal_replay_dataset(
    request: dict[str, Any],
    context_length: int,
    horizon: int,
) -> tuple[_Dataset | None, int, list[str]]:
    """Combine disjoint historical windows without ever bridging a gap.

    Every window is transformed independently by ``_causal_dataset``. Samples
    are then ordered by their real decision clock for the purged chronological
    split. The latest complete window alone supplies the current inference
    context, while all older windows contribute replay examples.
    """
    raw_windows = request.get("historicalWindows")
    windows = raw_windows if isinstance(raw_windows, list) else []
    datasets: list[_Dataset] = []
    identifiers: list[str] = []
    for index, raw in enumerate(windows):
        if not isinstance(raw, dict):
            continue
        dataset = _causal_dataset(
            list(raw.get("timestamps") or []),
            list(raw.get("closes") or []),
            context_length,
            horizon,
        )
        if dataset is None:
            continue
        datasets.append(dataset)
        identifiers.append(str(raw.get("sourceWindowId") or f"window-{index}"))
    if not datasets:
        fallback = _causal_dataset(
            list(request.get("timestamps") or []),
            list(request.get("closes") or []),
            context_length,
            horizon,
        )
        return fallback, 1 if fallback is not None else 0, ["latest_window"] if fallback is not None else []

    contexts = np.concatenate([dataset.contexts for dataset in datasets], axis=0)
    targets = np.concatenate([dataset.targets for dataset in datasets], axis=0)
    scales = np.concatenate([dataset.scales for dataset in datasets], axis=0)
    decision_times = np.concatenate(
        [dataset.decision_times for dataset in datasets], axis=0
    )
    order = np.argsort(decision_times, kind="stable")
    latest = max(datasets, key=lambda dataset: dataset.latest_decision_ms)
    ordered_times = decision_times[order]
    train_index = max(0, int(len(ordered_times) * 0.60) - 1)
    return (
        _Dataset(
            contexts=contexts[order],
            targets=targets[order],
            scales=scales[order],
            decision_times=ordered_times,
            latest_context=latest.latest_context,
            latest_scale=latest.latest_scale,
            latest_decision_ms=latest.latest_decision_ms,
            train_end_ms=int(ordered_times[train_index]),
        ),
        len(datasets),
        identifiers,
    )


def _conditioning(contexts: np.ndarray) -> np.ndarray:
    tail = contexts[:, -min(32, contexts.shape[1]):]
    summaries = np.column_stack(
        (
            contexts.mean(axis=1),
            contexts.std(axis=1),
            contexts[:, -1],
            contexts[:, -min(5, contexts.shape[1]):].mean(axis=1),
            np.max(np.abs(contexts), axis=1),
        )
    )
    return np.column_stack((tail, summaries))


@dataclass
class _DiffusionModel:
    denoisers: list[Any]
    betas: np.ndarray
    alphas: np.ndarray
    alpha_bars: np.ndarray
    horizon: int


def _noise_schedule(steps: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cosine schedule whose cumulative product terminates at ~0.

    `_sample` starts the reverse chain from a standard normal draw, which is
    only the correct forward marginal when `alpha_bars[-1]` is near zero. A
    linear ramp over the handful of steps this model can afford leaves roughly
    half the signal intact at the top of the chain, so the final denoiser is
    asked to work on inputs it never saw while fitting. The cosine schedule
    reaches a fully destroyed terminal state even at eight steps.
    """
    offset = 0.008
    grid = np.linspace(0, 1, steps + 1, dtype=np.float64)
    cumulative = np.cos((grid + offset) / (1.0 + offset) * np.pi / 2.0) ** 2
    cumulative = cumulative / cumulative[0]
    betas = np.clip(1.0 - (cumulative[1:] / cumulative[:-1]), 1e-4, 0.999)
    alphas = 1.0 - betas
    return betas, alphas, np.cumprod(alphas)


def _time_features(step: int, total_steps: int, rows: int) -> np.ndarray:
    phase = (step + 1) / total_steps
    values = np.asarray(
        [phase, np.sin(np.pi * phase), np.cos(np.pi * phase)],
        dtype=np.float64,
    )
    return np.repeat(values[None, :], rows, axis=0)


def _fit_diffusion(
    contexts: np.ndarray,
    targets: np.ndarray,
    steps: int,
    seed: int,
) -> _DiffusionModel:
    rng = np.random.default_rng(seed)
    betas, alphas, alpha_bars = _noise_schedule(steps)
    condition = _conditioning(contexts)
    # Stable portable inference reuses helpers from this module but performs
    # no fit.  Defer the heavyweight SciPy/sklearn import to the research
    # training path so the bounded current-opinion subprocess can start in
    # time even while another scientific job owns the CPU.
    from sklearn.linear_model import Ridge

    denoisers: list[Any] = []
    for step in range(steps):
        noise = rng.standard_normal(targets.shape)
        noisy = (
            np.sqrt(alpha_bars[step]) * targets
            + np.sqrt(1.0 - alpha_bars[step]) * noise
        )
        design = np.column_stack(
            (noisy, condition, _time_features(step, steps, len(contexts)))
        )
        denoiser = Ridge(alpha=2.0, fit_intercept=True)
        denoiser.fit(design, noise)
        denoisers.append(denoiser)
    return _DiffusionModel(denoisers, betas, alphas, alpha_bars, targets.shape[1])


def _sample(
    model: _DiffusionModel,
    context: np.ndarray,
    count: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    current = rng.standard_normal((count, model.horizon))
    condition = _conditioning(np.repeat(context[None, :], count, axis=0))
    for step in range(len(model.denoisers) - 1, -1, -1):
        design = np.column_stack(
            (
                current,
                condition,
                _time_features(step, len(model.denoisers), count),
            )
        )
        predicted_noise = model.denoisers[step].predict(design)
        mean = (
            current
            - model.betas[step]
            / np.sqrt(max(1.0 - model.alpha_bars[step], 1e-12))
            * predicted_noise
        ) / np.sqrt(model.alphas[step])
        if step > 0:
            # The posterior variance is bounded by beta; this simple DDPM
            # variance is conservative for a baseline scenario generator.
            current = mean + np.sqrt(model.betas[step]) * rng.standard_normal(current.shape)
        else:
            current = mean
        current = np.clip(current, -20.0, 20.0)
    return current


def _crps(samples: np.ndarray, actual: float) -> float:
    first = float(np.mean(np.abs(samples - actual)))
    pairwise = float(np.mean(np.abs(samples[:, None] - samples[None, :])))
    return first - 0.5 * pairwise


def _portable_artifact(
    model: _DiffusionModel,
    *,
    model_version: str,
    symbol: str,
    context_length: int,
    scenario_count: int,
    seed: int,
) -> dict[str, Any]:
    """Serialize only the fitted CPU model needed for causal inference.

    The checksum covers every numeric parameter and the stable model version.
    Current-state inference rejects any artifact whose checksum, dimensions or
    declared contract drift, so this is not a generic pickle/code-loading path.
    """
    payload: dict[str, Any] = {
        "contractVersion": PORTABLE_ARTIFACT_CONTRACT,
        "algorithm": "diffusion_scenarios",
        "modelVersion": model_version,
        "symbol": symbol,
        "contextLength": context_length,
        "horizon": model.horizon,
        "steps": len(model.denoisers),
        "scenarioCount": scenario_count,
        "seed": seed,
        "betas": model.betas.tolist(),
        "denoisers": [
            {
                "coefficient": np.asarray(denoiser.coef_, dtype=np.float64).tolist(),
                "intercept": np.asarray(denoiser.intercept_, dtype=np.float64).tolist(),
            }
            for denoiser in model.denoisers
        ],
    }
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    return {**payload, "artifactChecksum": sha256(encoded).hexdigest()}


def _evaluate(
    model: _DiffusionModel,
    train_targets: np.ndarray,
    contexts: np.ndarray,
    targets: np.ndarray,
    scales: np.ndarray,
    seed: int,
) -> dict[str, float]:
    if len(contexts) > 128:
        selected = np.linspace(0, len(contexts) - 1, 128, dtype=int)
        contexts = contexts[selected]
        targets = targets[selected]
        scales = scales[selected]
    rng = np.random.default_rng(seed + 17)
    maes: list[float] = []
    baseline_maes: list[float] = []
    crps_values: list[float] = []
    baseline_crps: list[float] = []
    coverages: list[float] = []
    direction_hits: list[float] = []
    for index, (context, target, scale) in enumerate(zip(contexts, targets, scales)):
        paths = _sample(model, context, 32, seed + 1_000 + index) * scale
        actual_path = target * scale
        path_totals = paths.sum(axis=1)
        actual_total = float(actual_path.sum())
        median_path = np.median(paths, axis=0)
        maes.append(float(np.mean(np.abs(median_path - actual_path))))
        crps_values.append(_crps(path_totals, actual_total))
        lower, upper = np.quantile(path_totals, [0.1, 0.9])
        coverages.append(float(lower <= actual_total <= upper))
        direction_hits.append(float(np.sign(np.median(path_totals)) == np.sign(actual_total)))

        sampled = train_targets[
            rng.integers(0, len(train_targets), size=32)
        ] * scale
        baseline_median = np.median(sampled, axis=0)
        baseline_maes.append(float(np.mean(np.abs(baseline_median - actual_path))))
        baseline_crps.append(_crps(sampled.sum(axis=1), actual_total))
    median_mae = float(np.mean(maes))
    bootstrap_mae = float(np.mean(baseline_maes))
    crps = float(np.mean(crps_values))
    bootstrap_crps_value = float(np.mean(baseline_crps))
    return {
        "lockedOosSamples": float(len(contexts)),
        "lockedOosMedianPathMae": median_mae,
        "bootstrapMedianPathMae": bootstrap_mae,
        "incrementalMedianMaeVsBootstrap": bootstrap_mae - median_mae,
        "lockedOosCrps": crps,
        "bootstrapCrps": bootstrap_crps_value,
        "incrementalCrpsVsBootstrap": bootstrap_crps_value - crps,
        "lockedOos80IntervalCoverage": float(np.mean(coverages)),
        "lockedOosDirectionalHitRate": float(np.mean(direction_hits)),
    }


def run_diffusion_baseline(request: dict[str, Any]) -> dict[str, Any]:
    symbol = str(request.get("symbol") or "").strip().upper()
    context_length = int(request.get("contextLength") or 64)
    horizon = int(request.get("horizon") or 5)
    steps = int(request.get("diffusionSteps") or 8)
    scenario_count = int(request.get("scenarioCount") or 96)
    seed = int(request.get("seed") or 42)
    if (
        not symbol
        or not 32 <= context_length <= 256
        or not 2 <= horizon <= 16
        or not 4 <= steps <= 24
        or not 32 <= scenario_count <= 512
    ):
        result = _base("diffusion_scenarios", "blocked", ["DIFFUSION_REQUEST_INVALID"])
        result["symbol"] = symbol or None
        return result

    dataset, replay_window_count, replay_window_ids = _causal_replay_dataset(
        request,
        context_length,
        horizon,
    )
    if dataset is None or len(dataset.contexts) < 320:
        result = _base(
            "diffusion_scenarios",
            "blocked",
            ["CAUSAL_CONTIGUOUS_M1_WINDOWS_BELOW_320"],
        )
        result.update({"symbol": symbol, "modelType": MODEL_TYPE})
        return result

    total = len(dataset.contexts)
    train_end = int(total * 0.60)
    validation_end = int(total * 0.80)
    # Purge the complete target horizon on both split boundaries.
    train_slice = slice(0, max(1, train_end - horizon))
    test_start = min(total, validation_end + horizon)
    if train_end - horizon < 192 or total - test_start < 48:
        result = _base(
            "diffusion_scenarios",
            "blocked",
            ["PURGED_TRAIN_OR_LOCKED_OOS_PARTITION_TOO_SMALL"],
        )
        result.update({"symbol": symbol, "modelType": MODEL_TYPE})
        return result

    model = _fit_diffusion(
        dataset.contexts[train_slice],
        dataset.targets[train_slice],
        steps,
        seed,
    )
    metrics = _evaluate(
        model,
        dataset.targets[train_slice],
        dataset.contexts[test_start:],
        dataset.targets[test_start:],
        dataset.scales[test_start:],
        seed,
    )
    incremental_value_proven = (
        metrics["incrementalMedianMaeVsBootstrap"] > 0
        and metrics["incrementalCrpsVsBootstrap"] > 0
        and 0.65 <= metrics["lockedOos80IntervalCoverage"] <= 0.95
    )
    scenarios = _sample(
        model,
        dataset.latest_context,
        scenario_count,
        seed + 99_000,
    ) * dataset.latest_scale
    cumulative = scenarios.sum(axis=1)
    transaction_cost = max(0.0, float(request.get("transactionCostReturn") or 0.0))
    up = float(np.mean(cumulative > transaction_cost))
    down = float(np.mean(cumulative < -transaction_cost))
    no_trade = max(0.0, 1.0 - up - down)
    mass = np.asarray([down, no_trade, up], dtype=np.float64)
    mass /= max(float(mass.sum()), 1e-12)
    prediction = int((-1, 0, 1)[int(np.argmax(mass))])
    model_hash = sha256(
        f"{DIFFUSION_CONTRACT}|{symbol}|{dataset.train_end_ms}|{context_length}|{horizon}|{steps}".encode()
    ).hexdigest()[:16]
    now_ms = _parse_timestamp(request.get("now"))
    if now_ms is None:
        now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    maximum_age = max(60, min(900, int(request.get("maxStateAgeSeconds") or 180))) * 1_000
    freshness_blockers: list[str] = []
    if not incremental_value_proven:
        freshness_blockers.append("DIFFUSION_INCREMENTAL_OOS_VALUE_NOT_PROVEN")
    if dataset.latest_decision_ms > now_ms + 5_000:
        freshness_blockers.append("LATEST_M1_DECISION_TIMESTAMP_FROM_FUTURE")
    elif now_ms - dataset.latest_decision_ms > maximum_age:
        freshness_blockers.append("LATEST_CLOSED_M1_SEQUENCE_STALE")

    result = _base(
        "diffusion_scenarios",
        "blocked" if freshness_blockers else "predicted",
        freshness_blockers,
    )
    model_version = f"diffusion-ridge-ddpm-dual-timescale-v2-{model_hash}"
    result.update(
        {
            "symbol": symbol,
            "timeframe": "M1",
            "horizon": f"{horizon}m",
            "timestamp": datetime.fromtimestamp(
                dataset.latest_decision_ms / 1_000,
                tz=timezone.utc,
            ).isoformat().replace("+00:00", "Z"),
            "modelType": MODEL_TYPE,
            "modelVersion": model_version,
            "architecture": "conditional_ridge_denoiser_ddpm_cpu_dual_timescale_v2",
            "inputContract": {
                "version": DIFFUSION_CONTRACT,
                "source": "closed_broker_m1_close",
                "contextLength": context_length,
                "horizon": horizon,
                "temporalReplay": {
                    "version": "disjoint_historical_windows_plus_latest_regime_v1",
                    "windowCount": replay_window_count,
                    "windowIds": replay_window_ids,
                    "gapBridgingAllowed": False,
                    "splitClock": "real_decision_timestamp",
                },
                "normalization": "per_window_past_only_median_mad_std_floor",
                "gapPolicy": "exact_60_second_contiguous_windows_only",
                "split": "purged_chronological_60_20_20_locked_holdout",
                "pointInTimeSafe": True,
            },
            "trainingEvidence": {
                "samples": total,
                "historicalReplayWindows": replay_window_count,
                "trainSamples": train_end - horizon,
                "lockedOosSamples": total - test_start,
                "diffusionSteps": steps,
                "scenarioCount": scenario_count,
                "metrics": metrics,
                "incrementalValueProven": incremental_value_proven,
            },
            "portableArtifact": _portable_artifact(
                model,
                model_version=model_version,
                symbol=symbol,
                context_length=context_length,
                scenario_count=scenario_count,
                seed=seed,
            ) if not freshness_blockers else None,
            "prediction": prediction if not freshness_blockers else None,
            "probabilities": {
                "-1": float(mass[0]),
                "0": float(mass[1]),
                "1": float(mass[2]),
            },
            "confidence": float(np.max(mass)),
            "scenarioDistribution": {
                "paths": scenario_count,
                "cumulativeReturnQ10": float(np.quantile(cumulative, 0.1)),
                "cumulativeReturnMedian": float(np.quantile(cumulative, 0.5)),
                "cumulativeReturnQ90": float(np.quantile(cumulative, 0.9)),
                "expectedCumulativeReturn": float(np.mean(cumulative)),
                "transactionCostReturn": transaction_cost,
            },
        }
    )
    return result
