from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class ForexTradingEnv(gym.Env):
    """Historical, cost-aware research environment with no broker integration.

    An action observed at index ``t`` sets the target position at price ``t``.
    The resulting position then earns the return from ``t`` to ``t + 1``. This
    ordering avoids crediting a newly selected action with an already-observed
    price move.
    """

    metadata = {"render_modes": []}

    HOLD = 0
    TARGET_LONG = 1
    TARGET_SHORT = 2
    TARGET_FLAT = 3
    REDUCE_HALF = 4

    def __init__(
        self,
        features: np.ndarray,
        prices: np.ndarray,
        initial_balance: float = 10_000,
        transaction_cost: float = 0.0001,
        max_steps: int = 5000,
        *,
        transaction_costs: np.ndarray | list[float] | None = None,
        spreads: np.ndarray | list[float] | None = None,
        position_sizes: np.ndarray | list[float] | None = None,
        next_is_contiguous: np.ndarray | list[bool] | None = None,
        default_position_size: float = 1.0,
        max_position_size: float = 5.0,
        random_start: bool = False,
        drawdown_limit: float = 0.20,
        reward_scale: float = 100.0,
        downside_penalty: float = 0.50,
        drawdown_penalty: float = 1.0,
        turnover_penalty: float = 0.001,
    ) -> None:
        super().__init__()
        values = np.asarray(features, dtype=np.float32)
        close = np.asarray(prices, dtype=np.float64)
        if values.ndim != 2 or len(values) != len(close) or len(close) < 3:
            raise ValueError("FEATURE_PRICE_DATA_REQUIRED")
        if not np.all(np.isfinite(values)):
            raise ValueError("FEATURES_MUST_BE_FINITE")
        if not np.all(np.isfinite(close)) or np.any(close <= 0):
            raise ValueError("PRICES_MUST_BE_POSITIVE_AND_FINITE")
        if initial_balance <= 0:
            raise ValueError("INITIAL_BALANCE_MUST_BE_POSITIVE")
        if max_steps < 1:
            raise ValueError("MAX_STEPS_MUST_BE_POSITIVE")
        if not 0 < drawdown_limit <= 1:
            raise ValueError("DRAWDOWN_LIMIT_OUT_OF_RANGE")
        if not 0 < default_position_size <= max_position_size:
            raise ValueError("POSITION_SIZE_OUT_OF_RANGE")
        if reward_scale <= 0:
            raise ValueError("REWARD_SCALE_MUST_BE_POSITIVE")
        if min(downside_penalty, drawdown_penalty, turnover_penalty) < 0:
            raise ValueError("REWARD_PENALTIES_MUST_BE_NON_NEGATIVE")

        self.features = values
        self.prices = close
        self.initial_balance = float(initial_balance)
        self.max_steps = min(int(max_steps), len(close) - 1)
        self.random_start = bool(random_start)
        self.drawdown_limit = float(drawdown_limit)
        self.reward_scale = float(reward_scale)
        self.downside_penalty = float(downside_penalty)
        self.drawdown_penalty = float(drawdown_penalty)
        self.turnover_penalty = float(turnover_penalty)
        self.max_position_size = float(max_position_size)
        self.transaction_costs = self._step_array(
            transaction_costs if transaction_costs is not None else transaction_cost,
            "TRANSACTION_COST",
        )
        self.spreads = self._step_array(
            spreads if spreads is not None else 0.0,
            "SPREAD",
        )
        self.position_sizes = self._step_array(
            position_sizes if position_sizes is not None else default_position_size,
            "POSITION_SIZE",
            upper_bound=self.max_position_size,
        )
        if next_is_contiguous is None:
            continuity = np.ones(len(close), dtype=bool)
            continuity[-1] = False
        else:
            continuity = np.asarray(next_is_contiguous, dtype=bool)
            if continuity.ndim != 1 or len(continuity) != len(close):
                raise ValueError("NEXT_IS_CONTIGUOUS_LENGTH_MISMATCH")
            if bool(continuity[-1]):
                raise ValueError("FINAL_TRANSITION_MUST_NOT_BE_CONTIGUOUS")
        self.next_is_contiguous = continuity
        self.episode_segments = self._episode_segments(continuity)
        if not self.episode_segments:
            raise ValueError("NO_CONTIGUOUS_PRICE_TRANSITIONS")

        # Five target-position actions: hold, long, short, flat, reduce-half.
        self.action_space = spaces.Discrete(5)
        # Portfolio state includes position, unrealized return, equity return,
        # drawdown, episode progress, current friction, and available size.
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(values.shape[1] + 7,),
            dtype=np.float32,
        )
        self.reset()

    @staticmethod
    def _episode_segments(continuity: np.ndarray) -> list[tuple[int, int]]:
        segments: list[tuple[int, int]] = []
        start = 0
        for index, is_contiguous in enumerate(continuity):
            if is_contiguous:
                continue
            # Endpoints are row indices; at least two rows are required for
            # one valid forward price transition.
            if index > start:
                segments.append((start, index))
            start = index + 1
        return segments

    def _segment_for_start(self, start_index: int) -> tuple[int, int]:
        for start, end in self.episode_segments:
            if start <= start_index < end:
                return start, end
        raise ValueError("START_INDEX_HAS_NO_CONTIGUOUS_TRANSITION")

    def _step_array(
        self,
        value: float | np.ndarray | list[float],
        name: str,
        *,
        upper_bound: float | None = None,
    ) -> np.ndarray:
        if np.isscalar(value):
            array = np.full(len(self.prices), float(value), dtype=np.float64)
        else:
            array = np.asarray(value, dtype=np.float64)
            if array.ndim != 1 or len(array) != len(self.prices):
                raise ValueError(f"{name}_LENGTH_MISMATCH")
        if not np.all(np.isfinite(array)) or np.any(array < 0):
            raise ValueError(f"{name}_MUST_BE_NON_NEGATIVE_AND_FINITE")
        if upper_bound is not None and np.any(array > upper_bound):
            raise ValueError(f"{name}_EXCEEDS_MAXIMUM")
        return array

    def _observation(self) -> np.ndarray:
        current_price = self.prices[self.index]
        unrealized_return = (
            self.position * ((current_price / self.entry_price) - 1.0)
            if self.position and self.entry_price > 0
            else 0.0
        )
        drawdown = 0.0 if self.peak <= 0 else max(0.0, (self.peak - self.balance) / self.peak)
        friction = self.transaction_costs[self.index] + (self.spreads[self.index] * 0.5)
        portfolio_state = np.asarray(
            [
                self.position,
                unrealized_return,
                (self.balance / self.initial_balance) - 1.0,
                drawdown,
                self.steps / max(1, self.max_steps),
                friction,
                self.position_sizes[self.index],
            ],
            dtype=np.float32,
        )
        return np.concatenate([self.features[self.index], portfolio_state]).astype(np.float32)

    def _target_position(self, action: int) -> float:
        size = float(self.position_sizes[self.index])
        if action == self.TARGET_LONG:
            return size
        if action == self.TARGET_SHORT:
            return -size
        if action == self.TARGET_FLAT:
            return 0.0
        if action == self.REDUCE_HALF:
            return self.position * 0.5
        return self.position

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        options = options or {}
        requested_start = options.get("start_index")
        if requested_start is not None:
            start_index = int(requested_start)
            if not 0 <= start_index < len(self.prices) - 1:
                raise ValueError("START_INDEX_OUT_OF_RANGE")
            _, segment_end = self._segment_for_start(start_index)
        elif self.random_start:
            valid_starts = np.flatnonzero(self.next_is_contiguous)
            start_index = int(valid_starts[int(self.np_random.integers(0, len(valid_starts)))])
            _, segment_end = self._segment_for_start(start_index)
        else:
            start_index, segment_end = self.episode_segments[0]

        requested_steps = int(options.get("max_steps", self.max_steps))
        if requested_steps < 1:
            raise ValueError("MAX_STEPS_MUST_BE_POSITIVE")
        self.episode_start_index = start_index
        self.episode_end_index = min(segment_end, start_index + requested_steps)
        self.index = start_index
        self.steps = 0
        self.balance = self.initial_balance
        self.peak = self.balance
        self.max_drawdown = 0.0
        self.position = 0.0
        self.entry_price = self.prices[start_index]
        self.trades = 0
        self.turnover = 0.0
        self.total_transaction_cost = 0.0
        self.total_spread_cost = 0.0
        self.active_steps = 0
        self.profitable_active_steps = 0
        self.net_returns: list[float] = []
        self.gross_returns: list[float] = []
        self.equity_curve: list[float] = [self.balance]
        return self._observation(), {
            "research_only": True,
            "episode_start_index": self.episode_start_index,
            "episode_end_index": self.episode_end_index,
            "temporal_segment_count": len(self.episode_segments),
        }

    def step(
        self,
        action: int,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action = int(action)
        if not self.action_space.contains(action):
            raise ValueError("ACTION_OUT_OF_RANGE")

        current_index = self.index
        if not self.next_is_contiguous[current_index]:
            raise RuntimeError("DISCONTIGUOUS_PRICE_TRANSITION_BLOCKED")
        current_price = self.prices[current_index]
        previous_position = self.position
        target_position = self._target_position(action)
        turnover = abs(target_position - previous_position)

        commission_cost = turnover * self.transaction_costs[current_index]
        # A one-way fill crosses half the quoted spread. A full reversal has
        # turnover two and therefore pays one complete spread.
        spread_cost = turnover * self.spreads[current_index] * 0.5
        execution_cost = commission_cost + spread_cost

        if turnover > 1e-12:
            self.trades += 1
            self.turnover += turnover
            self.total_transaction_cost += commission_cost
            self.total_spread_cost += spread_cost
            if target_position and (
                not previous_position
                or np.sign(target_position) != np.sign(previous_position)
                or abs(target_position) > abs(previous_position)
            ):
                self.entry_price = current_price
            elif not target_position:
                self.entry_price = current_price
        self.position = target_position

        # The decision made with observation t affects only the forward move.
        self.index += 1
        self.steps += 1
        next_price = self.prices[self.index]
        asset_return = (next_price / current_price) - 1.0
        market_return = self.position * asset_return
        net_return = market_return - execution_cost

        previous_drawdown = self.max_drawdown
        growth_factor = max(0.0, 1.0 + net_return)
        self.balance *= growth_factor
        self.peak = max(self.peak, self.balance)
        current_drawdown = 1.0 if self.peak <= 0 else max(0.0, (self.peak - self.balance) / self.peak)
        self.max_drawdown = max(self.max_drawdown, current_drawdown)
        drawdown_increase = max(0.0, self.max_drawdown - previous_drawdown)

        if abs(self.position) > 1e-12:
            self.active_steps += 1
            if net_return > 0:
                self.profitable_active_steps += 1
        self.gross_returns.append(float(market_return))
        self.net_returns.append(float(net_return))
        self.equity_curve.append(float(self.balance))

        scaled_net_return = net_return * self.reward_scale
        # Penalize downside and new drawdown on the same scale as return. The
        # previous implementation scaled return by 100 but not drawdown, which
        # made risk aversion almost irrelevant to the optimizer.
        downside_cost = max(0.0, -net_return) * self.reward_scale * self.downside_penalty
        drawdown_cost = drawdown_increase * self.reward_scale * self.drawdown_penalty
        turnover_cost = turnover * self.turnover_penalty
        reward = scaled_net_return - downside_cost - drawdown_cost - turnover_cost
        terminated = (
            self.index >= self.episode_end_index
            or self.index >= len(self.prices) - 1
            or self.max_drawdown >= self.drawdown_limit
            or self.balance <= 0
        )
        truncated = self.steps >= self.max_steps and not terminated
        info = {
            "balance": self.balance,
            "position": self.position,
            "target_position": target_position,
            "asset_return": asset_return,
            "market_return": market_return,
            "net_return": net_return,
            "transaction_cost": commission_cost,
            "spread_cost": spread_cost,
            "drawdown": current_drawdown,
            "max_drawdown": self.max_drawdown,
            "turnover": turnover,
            "cumulative_turnover": self.turnover,
            "reward_net_return": scaled_net_return,
            "reward_downside_cost": downside_cost,
            "reward_drawdown_cost": drawdown_cost,
            "reward_turnover_cost": turnover_cost,
            "trades": self.trades,
            "research_only": True,
        }
        return self._observation(), float(reward), terminated, truncated, info

    def episode_summary(self, total_reward: float) -> dict[str, float]:
        returns = np.asarray(self.net_returns, dtype=np.float64)
        return_volatility = float(np.std(returns, ddof=1)) if len(returns) > 1 else 0.0
        mean_return = float(np.mean(returns)) if len(returns) else 0.0
        sharpe = (
            float((mean_return / return_volatility) * np.sqrt(len(returns)))
            if return_volatility > 0
            else 0.0
        )
        return {
            "total_reward": float(total_reward),
            "initial_balance": float(self.initial_balance),
            "final_balance": float(self.balance),
            "total_return": float((self.balance / self.initial_balance) - 1.0),
            "max_drawdown": float(self.max_drawdown),
            "turnover": float(self.turnover),
            "number_of_trades": float(self.trades),
            "win_rate": float(self.profitable_active_steps / self.active_steps)
            if self.active_steps
            else 0.0,
            "exposure": float(self.active_steps / self.steps) if self.steps else 0.0,
            "transaction_cost": float(self.total_transaction_cost),
            "spread_cost": float(self.total_spread_cost),
            "total_execution_cost": float(
                self.total_transaction_cost + self.total_spread_cost
            ),
            "return_volatility": return_volatility,
            "sharpe": sharpe,
            "steps": float(self.steps),
            "start_index": float(self.episode_start_index),
            "end_index": float(self.index),
        }
