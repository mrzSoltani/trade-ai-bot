from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


StrategyName = Literal[
    "no_trade",
    "fixed_exposure",
    "sma_crossover",
    "breakout",
    "mean_reversion",
    "volatility_targeting",
    "technical_only",
    "news_only",
    "macro_only",
    "technical_news",
    "full_ensemble",
    "rl_policy_research_only",
]


class BacktestCandle(BaseModel):
    """One point-in-time market bar.

    ``signal`` is a target position known only after this bar closes. It may
    be executed no earlier than the next bar.
    """

    model_config = ConfigDict(allow_inf_nan=False)

    timestamp: datetime
    available_time: datetime | None = None
    open: float = Field(gt=0)
    high: float = Field(gt=0)
    low: float = Field(gt=0)
    close: float = Field(gt=0)
    signal: float = Field(default=0, ge=-1, le=1)
    bid: float | None = Field(default=None, gt=0)
    ask: float | None = Field(default=None, gt=0)
    spread_points: float = Field(default=0, ge=0)
    tick_volume: float | None = Field(default=None, ge=0)
    real_volume: float | None = Field(default=None, ge=0)
    tick_count: int | None = Field(default=None, ge=0)
    volatility: float | None = Field(default=None, ge=0)
    event_intensity: float = Field(default=0, ge=0, le=1)
    news_blackout: bool = False
    market_open: bool = True
    stale: bool = False

    @model_validator(mode="after")
    def validate_prices(self) -> "BacktestCandle":
        if self.timestamp.tzinfo is None or self.timestamp.utcoffset() is None:
            raise ValueError("TIMESTAMP_TIMEZONE_REQUIRED")
        if (
            self.available_time is not None
            and (
                self.available_time.tzinfo is None
                or self.available_time.utcoffset() is None
            )
        ):
            raise ValueError("AVAILABLE_TIME_TIMEZONE_REQUIRED")
        if self.high < max(self.open, self.close, self.low):
            raise ValueError("CANDLE_HIGH_INVALID")
        if self.low > min(self.open, self.close, self.high):
            raise ValueError("CANDLE_LOW_INVALID")
        if self.bid is not None and self.ask is not None and self.ask < self.bid:
            raise ValueError("CROSSED_BID_ASK")
        if (self.bid is None) != (self.ask is None):
            raise ValueError("BID_AND_ASK_MUST_BE_SUPPLIED_TOGETHER")
        if (
            self.available_time is not None
            and self.available_time < self.timestamp
        ):
            raise ValueError("AVAILABLE_TIME_PRECEDES_EVENT_TIME")
        return self


class ExecutionAssumptions(BaseModel):
    """Versioned broker/execution assumptions shared by all strategies."""

    model_config = ConfigDict(allow_inf_nan=False)

    version: str = "realistic-execution-v1"
    point_size: float = Field(default=0.00001, gt=0)
    digits: int = Field(default=5, ge=0, le=16)
    contract_size: float = Field(default=100_000, gt=0)
    min_lot: float = Field(default=0.01, gt=0)
    max_lot: float = Field(default=100.0, gt=0)
    lot_step: float = Field(default=0.01, gt=0)
    max_target_lot: float = Field(default=0.01, gt=0)
    stop_level_points: float = Field(default=0, ge=0)
    freeze_level_points: float = Field(default=0, ge=0)
    commission_per_lot_per_side: float = Field(default=0, ge=0)
    base_slippage_points: float = Field(default=1, ge=0)
    slippage_range_factor: float = Field(default=0.01, ge=0, le=1)
    slippage_event_factor: float = Field(default=1, ge=0, le=20)
    market_impact_bps_per_lot: float = Field(default=0, ge=0, le=1_000)
    swap_long_per_lot_day: float = 0
    swap_short_per_lot_day: float = 0
    financing_bps_annual: float = Field(default=0, ge=0, le=10_000)
    latency_ms: int = Field(default=250, ge=0, le=300_000)
    rejection_probability: float = Field(default=0, ge=0, le=1)
    partial_fill_probability: float = Field(default=0, ge=0, le=1)
    minimum_fill_fraction: float = Field(default=0.5, gt=0, le=1)
    leverage: float = Field(default=100, gt=0, le=10_000)
    margin_call_level: float = Field(default=1.0, gt=0)
    stop_out_level: float = Field(default=0.5, gt=0)
    spread_multiplier: float = Field(default=1, ge=0, le=10)
    cost_stress_multiplier: float = Field(default=1, ge=0, le=10)
    seed: int = Field(default=42, ge=0, le=2_147_483_647)

    @model_validator(mode="after")
    def validate_execution_contract(self) -> "ExecutionAssumptions":
        if self.max_lot < self.min_lot:
            raise ValueError("MAX_LOT_BELOW_MIN_LOT")
        if self.max_target_lot > self.max_lot:
            raise ValueError("TARGET_LOT_ABOVE_BROKER_MAX")
        if self.stop_out_level >= self.margin_call_level:
            raise ValueError("STOP_OUT_MUST_BE_BELOW_MARGIN_CALL")
        return self


class BacktestRequest(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    backtest_id: str = Field(min_length=1, max_length=160)
    strategy: StrategyName
    candles: list[BacktestCandle] = Field(min_length=60, max_length=100_000)
    initial_balance: float = Field(default=10_000, gt=0)
    stop_loss_points: float = Field(default=200, gt=0)
    take_profit_points: float = Field(default=400, gt=0)
    max_daily_drawdown: float = Field(default=0.02, gt=0, le=0.5)
    max_trades_per_day: int = Field(default=3, ge=1, le=500)
    signal_threshold: float = Field(default=0.25, ge=0, le=1)
    execution: ExecutionAssumptions = Field(default_factory=ExecutionAssumptions)
    fixed_exposure_target: float = Field(default=1, ge=-1, le=1)
    fast_window: int = Field(default=10, ge=2, le=5_000)
    slow_window: int = Field(default=30, ge=3, le=10_000)
    baseline_lookback: int = Field(default=20, ge=3, le=10_000)
    mean_reversion_zscore: float = Field(default=1, gt=0, le=10)
    volatility_lookback: int = Field(default=20, ge=3, le=10_000)
    target_bar_volatility: float = Field(
        default=0.001,
        gt=0,
        le=1,
    )

    # Compatibility fields accepted by the old endpoint. When supplied they
    # override the equivalent v1 execution assumption.
    point_size: float | None = Field(default=None, gt=0)
    lot: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def validate_chronology_and_geometry(self) -> "BacktestRequest":
        if self.take_profit_points / self.stop_loss_points < 2:
            raise ValueError("MINIMUM_RISK_REWARD_IS_TWO")
        timestamps = [item.timestamp for item in self.candles]
        if any(right <= left for left, right in zip(timestamps, timestamps[1:])):
            raise ValueError("CANDLES_MUST_BE_STRICTLY_CHRONOLOGICAL")
        if self.fast_window >= self.slow_window:
            raise ValueError("FAST_WINDOW_MUST_BE_BELOW_SLOW_WINDOW")
        return self


class BacktestComparisonRequest(BaseModel):
    """Run causal baselines against exactly the same data and costs."""

    comparison_id: str = Field(min_length=1, max_length=160)
    base: BacktestRequest
    strategies: list[StrategyName] = Field(
        default_factory=lambda: [
            "no_trade",
            "fixed_exposure",
            "sma_crossover",
            "breakout",
            "mean_reversion",
            "volatility_targeting",
        ],
        min_length=1,
        max_length=12,
    )

    @model_validator(mode="after")
    def validate_unique_strategies(self) -> "BacktestComparisonRequest":
        if len(set(self.strategies)) != len(self.strategies):
            raise ValueError("COMPARISON_STRATEGIES_MUST_BE_UNIQUE")
        return self
