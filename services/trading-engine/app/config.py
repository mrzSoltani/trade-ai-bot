from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        extra="ignore",
    )

    api_internal_secret: str = "change_me_internal_secret_please_change"
    mt5_enabled: bool = True
    mt5_login: int | None = None
    mt5_password: str | None = None
    mt5_server: str | None = None
    # Optional, isolated credentials for a future real account.  Demo remains
    # the default.  Switching TRADING_MODE alone cannot silently reuse these;
    # the independent live enable/confirmation and broker account checks are
    # still required at every order boundary.
    mt5_real_login: int | None = None
    mt5_real_password: str | None = None
    mt5_real_server: str | None = None
    mt5_path: str | None = None
    mt5_timeout_ms: int = 60_000
    # Connection/login probing is kept shorter than the general MT5 request
    # budget so a dead terminal cannot hold every health/API worker for tens of
    # seconds.  A later attempt is allowed after the failure cooldown.
    mt5_connect_timeout_ms: int = Field(
        default=5_000,
        ge=1_000,
        le=60_000,
    )
    # Avoid hammering a disconnected terminal from dashboard/API polling.  A
    # nonzero cooldown never bypasses an order-boundary account re-check; it
    # only suppresses repeated transient connection attempts.
    mt5_connect_failure_cooldown_seconds: float = Field(
        default=30.0,
        ge=0,
        le=300,
    )
    mt5_magic: int = 115001
    # Candidate Demo observations get their own magic number.  It creates a
    # clean, auditable risk/performance cohort without allowing the candidate
    # lane to inherit historical Fast/RL/legacy bot losses on the same Demo
    # account.  This is never a Live-execution switch.
    unified_candidate_mt5_magic: int = Field(
        default=115101,
        ge=1,
        le=2_147_483_647,
    )
    # Rejected per-symbol artifacts use a completely separate Demo learning
    # cohort.  Its deals must never be attributed to the quality-passed
    # candidate, approved execution, smoke tests, or the legacy bot.
    unified_learning_canary_mt5_magic: int = Field(
        default=115201,
        ge=1,
        le=2_147_483_647,
    )
    # Durable local nonce/idempotency and tamper-evident audit ledger.  This
    # does not enable execution; all existing demo/live opt-ins still apply.
    execution_ledger_path: Path = (
        PROJECT_ROOT / "storage" / "execution-ledger.sqlite3"
    )
    # Broker-terminal clock normalization.  Prefer automatic live detection;
    # the fallback protects startup/backfill before enough advancing tick
    # samples exist.  An explicit value, when set, disables auto-detection.
    mt5_server_time_offset_seconds: int | None = Field(
        default=None,
        ge=-14 * 60 * 60,
        le=14 * 60 * 60,
    )
    mt5_server_time_offset_fallback_seconds: int | None = Field(
        default=None,
        ge=-14 * 60 * 60,
        le=14 * 60 * 60,
    )
    mt5_server_time_schedule: Literal["fixed", "us_dst_eet"] = "fixed"

    # Explicitly opt-in diagnostic execution.  Smoke-test deals use a
    # different magic number so they never enter the strategy performance or
    # risk counters, which intentionally filter on ``mt5_magic``.
    demo_smoke_test_enabled: bool = False
    demo_smoke_test_magic: int = Field(default=9115001, ge=1, le=2_147_483_647)

    auto_trade_enabled: bool = False
    trading_mode: Literal["demo", "live"] = "demo"
    live_trading_enabled: bool = False
    demo_unrestricted_execution_enabled: bool = False
    live_trading_confirmation: str = ""
    require_take_profit: bool = True
    trade_symbols: str = "EURUSD,GBPUSD,USDJPY,XAUUSD,DJIUSD"

    account_risk_per_trade: float = Field(default=0.005, gt=0, le=0.01)
    max_order_lot: float = Field(default=0.01, gt=0, le=1)
    stop_atr_multiplier: float = Field(default=1.25, ge=0.5, le=10)
    target_atr_multiplier: float = Field(default=2.5, ge=0.5, le=20)
    # This is checked against the executable entry price, fixed SL/TP and a
    # worst-case fill at the configured MT5 deviation.  Keeping the lower
    # bound at 2 prevents any runtime override from silently restoring the old
    # sub-2 scalp geometry.
    minimum_effective_risk_reward: float = Field(default=2.0, ge=2.0, le=10)
    max_daily_drawdown: float = Field(default=0.02, gt=0, le=0.1)
    max_total_drawdown: float = Field(default=0.08, gt=0, le=0.2)
    max_trades_per_day: int = Field(default=3, ge=1, le=100)
    max_open_positions: int = Field(default=1, ge=1, le=20)
    max_consecutive_losses: int = Field(default=3, ge=1, le=20)
    min_trade_confidence: float = Field(default=0.72, ge=0, le=1)
    stale_market_data_max_seconds: float = Field(default=120, gt=0)
    stale_news_data_max_seconds: float = Field(default=1800, gt=0)
    max_spread_eurusd_points: float = 25
    max_spread_xauusd_points: float = 80
    max_spread_djiusd_points: float = Field(default=800, gt=0)
    order_deviation_points: int = Field(default=10, ge=0, le=100)

    # Fast scalp is deliberately a separate, tighter policy.  It is enabled
    # only for the demo account until a model has passed the same validation
    # and approval gates as the standard strategy.
    fast_scalp_enabled: bool = True
    fast_scalp_opening_seconds: int = Field(default=5, ge=1, le=20)
    fast_scalp_max_hold_seconds: int = Field(default=900, ge=60, le=3600)
    # Defaults preserve the same minimum 2R geometry as the unified paper
    # plan.  The execution gate still recomputes effective RR after spread and
    # deviation, so these are not a bypass.
    fast_scalp_stop_atr_multiplier: float = Field(default=0.75, ge=0.2, le=3)
    fast_scalp_target_atr_multiplier: float = Field(default=1.5, ge=0.2, le=5)
    fast_scalp_max_spread_eurusd_points: float = Field(default=18, gt=0)
    fast_scalp_max_spread_xauusd_points: float = Field(default=60, gt=0)
    fast_scalp_max_spread_djiusd_points: float = Field(default=600, gt=0)
    fast_scalp_min_trade_confidence: float = Field(default=0.60, ge=0, le=1)
    fast_scalp_max_trades_per_day: int = Field(default=12, ge=1, le=100)
    fast_scalp_max_signal_age_seconds: float = Field(default=20, gt=0, le=120)
    fast_scalp_demo_exploration_enabled: bool = False
    fast_scalp_demo_min_trade_confidence: float = Field(default=0.45, ge=0, le=1)
    fast_scalp_demo_stop_atr_multiplier: float = Field(default=0.75, ge=0.2, le=3)
    fast_scalp_demo_max_trades_per_day: int = Field(default=96, ge=1, le=240)
    fast_scalp_demo_max_consecutive_losses: int = Field(default=12, ge=1, le=50)
    fast_scalp_demo_max_daily_drawdown: float = Field(default=0.10, gt=0, le=0.25)
    fast_scalp_demo_max_total_drawdown: float = Field(default=0.20, gt=0, le=0.50)

    # Rejected/trained Unified bundles may be mirrored to MT5 only when the
    # terminal itself reports a Demo account.  This lane is independent from
    # legacy Fast/RL execution and remains impossible in live mode.
    unified_candidate_demo_direct_enabled: bool = False
    unified_candidate_demo_execution_enabled: bool = False
    # A rejected bundle remains blocked unless this separate Demo-research
    # opt-in is enabled.  The execution gate additionally requires both the
    # configured and the connected MT5 account to be Demo with Live disabled.
    unified_candidate_demo_allow_rejected_exploration: bool = False
    unified_candidate_demo_min_trade_confidence: float = Field(default=0.20, ge=0, le=1)
    unified_candidate_demo_max_spread_eurusd_points: float = Field(default=25, gt=0)
    unified_candidate_demo_max_spread_xauusd_points: float = Field(default=80, gt=0)
    unified_candidate_demo_max_spread_djiusd_points: float = Field(default=600, gt=0)
    unified_candidate_demo_max_trades_per_day: int = Field(default=96, ge=1, le=1000)
    unified_candidate_demo_max_open_positions: int = Field(default=6, ge=1, le=100)
    unified_candidate_demo_max_consecutive_losses: int = Field(default=25, ge=1, le=1000)
    # Raw loss-streak evidence is never erased.  Only its effective gate value
    # may cool down, and only for the isolated Unified candidate on an actual
    # Demo account while every Live switch is off.
    unified_candidate_demo_loss_streak_cooldown_minutes: int = Field(
        default=360,
        ge=1,
        le=10_080,
    )
    unified_candidate_demo_max_daily_drawdown: float = Field(default=0.10, gt=0, le=0.25)
    unified_candidate_demo_max_total_drawdown: float = Field(default=0.20, gt=0, le=0.50)
    unified_candidate_demo_stop_atr_multiplier: float = Field(default=0.75, ge=0.2, le=5)
    unified_candidate_demo_target_atr_multiplier: float = Field(default=1.5, ge=0.4, le=10)

    # Explicit exploration-only lane for rejected, single-symbol Unified v7
    # artifacts. The limits below are bounded in the schema and are separate
    # from both approved execution and the quality-passed candidate cohort.
    unified_learning_canary_enabled: bool = False
    # Explicit Demo-research opt-in. This can suppress only the canary's
    # daily/total drawdown blockers after the broker account is verified Demo;
    # every other execution and risk guard remains active.
    unified_learning_canary_demo_drawdown_bypass_enabled: bool = False
    unified_learning_canary_min_trade_confidence: float = Field(default=0.20, ge=0, le=1)
    unified_learning_canary_max_trades_per_day: int = Field(default=48, ge=1, le=48)
    unified_learning_canary_max_open_positions: int = Field(default=2, ge=1, le=2)
    unified_learning_canary_max_consecutive_losses: int = Field(default=8, ge=1, le=8)
    unified_learning_canary_loss_streak_cooldown_minutes: int = Field(default=180, ge=1, le=10_080)
    unified_learning_canary_max_daily_drawdown: float = Field(default=0.05, gt=0, le=0.05)
    unified_learning_canary_max_total_drawdown: float = Field(default=0.12, gt=0, le=0.12)
    unified_learning_canary_max_hold_minutes: int = Field(default=30, ge=5, le=1440)

    # Evaluated RL policies are permitted to explore only on an actual demo
    # account. This switch remains independent from generic auto trading.
    rl_demo_execution_enabled: bool = False
    rl_demo_allow_rejected_exploration: bool = False
    rl_demo_min_trade_confidence: float = Field(default=0.22, ge=0, le=1)
    rl_demo_max_trades_per_day: int = Field(default=32, ge=1, le=96)
    rl_demo_max_consecutive_losses: int = Field(default=3, ge=1, le=50)
    rl_demo_max_daily_drawdown: float = Field(default=0.02, gt=0, le=0.25)
    rl_demo_max_total_drawdown: float = Field(default=0.08, gt=0, le=0.50)
    rl_demo_stop_atr_multiplier: float = Field(default=0.75, ge=0.2, le=5)
    rl_demo_target_atr_multiplier: float = Field(default=1.5, ge=0.2, le=10)
    rl_demo_max_spread_eurusd_points: float = Field(default=20, gt=0)
    rl_demo_max_spread_xauusd_points: float = Field(default=60, gt=0)
    rl_demo_max_spread_djiusd_points: float = Field(default=600, gt=0)

    @field_validator("mt5_real_login", mode="before")
    @classmethod
    def empty_real_login_is_unset(cls, value: object) -> object:
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
        return value

    @model_validator(mode="after")
    def select_mt5_account_credentials(self) -> "Settings":
        if self.trading_mode == "live":
            if self.mt5_real_login is not None:
                self.mt5_login = self.mt5_real_login
            if self.mt5_real_password:
                self.mt5_password = self.mt5_real_password
            if self.mt5_real_server:
                self.mt5_server = self.mt5_real_server
        return self

    @property
    def allowed_symbols(self) -> set[str]:
        return {
            value.strip().upper()
            for value in self.trade_symbols.split(",")
            if value.strip()
        }

    @property
    def demo_unrestricted_active(self) -> bool:
        """Bypass research-only soft limits, never Demo/account safeguards."""
        return (
            self.demo_unrestricted_execution_enabled
            and self.trading_mode == "demo"
            and not self.live_trading_enabled
        )

    def max_spread_for(self, symbol: str, strategy: str = "standard") -> float:
        normalized = strategy.lower()
        fast = normalized == "fast_scalp"
        rl_demo = normalized == "rl_demo"
        unified_candidate = normalized == "unified_candidate"
        unified_learning_canary = normalized == "unified_learning_canary"
        if symbol.upper() == "XAUUSD":
            return self.fast_scalp_max_spread_xauusd_points if fast else self.rl_demo_max_spread_xauusd_points if rl_demo else self.unified_candidate_demo_max_spread_xauusd_points if (unified_candidate or unified_learning_canary) else self.max_spread_xauusd_points
        if symbol.upper() == "DJIUSD":
            return self.fast_scalp_max_spread_djiusd_points if fast else self.rl_demo_max_spread_djiusd_points if rl_demo else self.unified_candidate_demo_max_spread_djiusd_points if (unified_candidate or unified_learning_canary) else self.max_spread_djiusd_points
        return self.fast_scalp_max_spread_eurusd_points if fast else self.rl_demo_max_spread_eurusd_points if rl_demo else self.unified_candidate_demo_max_spread_eurusd_points if (unified_candidate or unified_learning_canary) else self.max_spread_eurusd_points

    def account_mode_block_reason(self, actual_is_demo: bool) -> str | None:
        if self.trading_mode == "demo":
            return None if actual_is_demo else "MT5_DEMO_ACCOUNT_REQUIRED"
        if actual_is_demo:
            return "MT5_LIVE_ACCOUNT_REQUIRED"
        if not self.live_trading_enabled:
            return "LIVE_TRADING_DISABLED"
        if self.live_trading_confirmation != "I_UNDERSTAND_REAL_MONEY_RISK":
            return "LIVE_TRADING_CONFIRMATION_REQUIRED"
        return None


settings = Settings()
