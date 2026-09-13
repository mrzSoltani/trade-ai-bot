from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np


def run_policy_episode(
    environment: Any,
    policy: Any,
    *,
    reset_options: Mapping[str, Any] | None = None,
    seed: int | None = None,
) -> dict[str, float]:
    observation, _ = environment.reset(
        seed=seed,
        options=dict(reset_options or {}),
    )
    done = False
    total_reward = 0.0
    while not done:
        action, _ = policy.predict(observation, deterministic=True)
        observation, reward, terminated, truncated, _ = environment.step(int(action))
        total_reward += float(reward)
        done = terminated or truncated
    return environment.episode_summary(total_reward)


def run_policy_contiguous_episodes(
    environment: Any,
    policy: Any,
    *,
    seed: int | None = None,
) -> list[dict[str, float]]:
    """Evaluate every real temporal segment without crossing a data gap."""
    records: list[dict[str, float]] = []
    for segment_index, (segment_start, segment_end) in enumerate(
        environment.episode_segments
    ):
        start = segment_start
        while start < segment_end:
            steps = min(environment.max_steps, segment_end - start)
            records.append(
                run_policy_episode(
                    environment,
                    policy,
                    reset_options={"start_index": start, "max_steps": steps},
                    seed=None if seed is None else seed + segment_index,
                )
            )
            start += steps
    return records


def aggregate_episode_metrics(records: list[dict[str, float]]) -> dict[str, float]:
    if not records:
        return {
            "mean_reward": 0.0,
            "mean_return": 0.0,
            "worst_return": 0.0,
            "max_drawdown": 0.0,
            "mean_turnover": 0.0,
            "number_of_trades": 0.0,
            "episodes": 0.0,
        }

    def values(key: str) -> np.ndarray:
        return np.asarray([record.get(key, 0.0) for record in records], dtype=np.float64)

    returns = values("total_return")
    compounded_return = float(np.prod(1.0 + returns) - 1.0)
    return {
        "mean_reward": float(np.mean(values("total_reward"))),
        "mean_return": float(np.mean(returns)),
        "total_return": compounded_return,
        "total_reward": float(np.sum(values("total_reward"))),
        "median_return": float(np.median(returns)),
        "worst_return": float(np.min(returns)),
        "best_return": float(np.max(returns)),
        "mean_final_balance": float(np.mean(values("final_balance"))),
        "max_drawdown": float(np.max(values("max_drawdown"))),
        "mean_drawdown": float(np.mean(values("max_drawdown"))),
        "mean_turnover": float(np.mean(values("turnover"))),
        "number_of_trades": float(np.sum(values("number_of_trades"))),
        "mean_win_rate": float(np.mean(values("win_rate"))),
        "mean_exposure": float(np.mean(values("exposure"))),
        "mean_sharpe": float(np.mean(values("sharpe"))),
        "total_execution_cost": float(np.sum(values("total_execution_cost"))),
        "steps": float(np.sum(values("steps"))),
        "episodes": float(len(records)),
    }


def evaluate_policy_research_only(
    environment: Any,
    policy: Any,
    episodes: int = 1,
) -> dict[str, float]:
    records = [
        run_policy_episode(environment, policy, seed=episode)
        for episode in range(episodes)
    ]
    return aggregate_episode_metrics(records)
