from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from ..envs.forex_trading_env import ForexTradingEnv
from .backtest_policy import (
    aggregate_episode_metrics,
    run_policy_contiguous_episodes,
)


def walk_forward_windows(
    length: int,
    train_size: int,
    test_size: int,
) -> Iterator[tuple[int, int, int, int]]:
    start = 0
    while start + train_size + test_size <= length:
        yield (
            start,
            start + train_size,
            start + train_size,
            start + train_size + test_size,
        )
        start += test_size


def evaluate_walk_forward_policy(
    policy,
    features: np.ndarray,
    prices: np.ndarray,
    *,
    initial_balance: float,
    max_steps: int,
    transaction_costs: np.ndarray,
    spreads: np.ndarray,
    position_sizes: np.ndarray,
    next_is_contiguous: np.ndarray | None = None,
    folds: int,
    drawdown_limit: float,
    reward_scale: float = 100.0,
    downside_penalty: float = 0.50,
    drawdown_penalty: float = 1.0,
    turnover_penalty: float = 0.001,
) -> tuple[dict[str, float], list[dict[str, float]]]:
    """Evaluate a frozen policy on consecutive, non-overlapping OOS folds.

    This is deliberately evaluation-only: deployment and broker execution are
    outside the RL lab. Model retraining remains the responsibility of the
    outer research orchestrator.
    """

    if folds < 1 or len(prices) < 100:
        return {"folds": 0.0}, []
    effective_folds = min(folds, max(1, len(prices) // 50))
    boundaries = np.linspace(0, len(prices), effective_folds + 1, dtype=int)
    records: list[dict[str, float]] = []
    fold_summaries: list[dict[str, float]] = []
    for fold in range(effective_folds):
        start, end = int(boundaries[fold]), int(boundaries[fold + 1])
        # Every fold needs at least two forward transitions.
        if end - start < 3:
            continue
        fold_continuity = None
        if next_is_contiguous is not None:
            fold_continuity = np.asarray(next_is_contiguous[start:end], dtype=bool)
            fold_continuity[-1] = False
            if not np.any(fold_continuity):
                continue
        environment = ForexTradingEnv(
            features[start:end],
            prices[start:end],
            initial_balance=initial_balance,
            max_steps=min(max_steps, end - start - 1),
            transaction_costs=transaction_costs[start:end],
            spreads=spreads[start:end],
            position_sizes=position_sizes[start:end],
            next_is_contiguous=fold_continuity,
            random_start=False,
            drawdown_limit=drawdown_limit,
            reward_scale=reward_scale,
            downside_penalty=downside_penalty,
            drawdown_penalty=drawdown_penalty,
            turnover_penalty=turnover_penalty,
        )
        fold_records = run_policy_contiguous_episodes(environment, policy)
        if not fold_records:
            continue
        for record in fold_records:
            record["fold"] = float(fold)
            record["fold_start"] = float(start)
            record["fold_end"] = float(end)
            records.append(record)
        summary = aggregate_episode_metrics(fold_records)
        summary["fold"] = float(fold)
        summary["fold_start"] = float(start)
        summary["fold_end"] = float(end)
        fold_summaries.append(summary)

    # A fold can contain several real temporal episodes.  Reporting the number
    # of episodes as the fold count inflated the evidence in gappy datasets.
    # Fold-level return/trade statistics below are therefore calculated after
    # aggregating every episode inside its assigned chronological fold.
    metrics = aggregate_episode_metrics(records)
    fold_returns = np.asarray(
        [record.get("total_return", 0.0) for record in fold_summaries],
        dtype=np.float64,
    )
    metrics["folds"] = float(len(fold_summaries))
    metrics["mean_return"] = (
        float(np.mean(fold_returns)) if len(fold_returns) else 0.0
    )
    metrics["median_return"] = (
        float(np.median(fold_returns)) if len(fold_returns) else 0.0
    )
    metrics["worst_return"] = (
        float(np.min(fold_returns)) if len(fold_returns) else 0.0
    )
    metrics["mean_sharpe"] = (
        float(np.mean([
            record.get("mean_sharpe", 0.0) for record in fold_summaries
        ]))
        if fold_summaries
        else 0.0
    )
    metrics["mean_exposure"] = (
        float(np.mean([
            record.get("mean_exposure", 0.0) for record in fold_summaries
        ]))
        if fold_summaries
        else 0.0
    )
    metrics["max_drawdown"] = max(
        (record.get("max_drawdown", 0.0) for record in fold_summaries),
        default=0.0,
    )
    metrics["number_of_trades"] = float(sum(
        record.get("number_of_trades", 0.0) for record in fold_summaries
    ))
    metrics["minimum_fold_trades"] = float(
        min(
            (
                record.get("number_of_trades", 0.0)
                for record in fold_summaries
            ),
            default=0.0,
        )
    )
    metrics["median_fold_trades"] = float(
        np.median([
            record.get("number_of_trades", 0.0)
            for record in fold_summaries
        ])
    ) if fold_summaries else 0.0
    return metrics, records
