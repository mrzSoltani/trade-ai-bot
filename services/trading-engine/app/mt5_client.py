from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from functools import wraps
from pathlib import Path
from threading import Lock, RLock
from time import monotonic
from typing import Any, Mapping
from uuid import uuid4

from .config import Settings
from .execution_guard import (
    ExecutionLedger,
    authorization_lineage,
    order_request_fingerprint,
    verify_risk_authorization,
)
from .logger import get_logger, log_event
from .risk_client import common_execution_gate, local_execution_gate
from .schemas import (
    DemoSmokeCycle,
    DemoSmokeTestRequest,
    DemoSmokeTestResponse,
    OrderPlanRequest,
    OrderPlanResponse,
    OrderRequest,
    OrderResponse,
    PositionProtectionRequest,
)

try:
    import MetaTrader5 as mt5  # type: ignore[import-not-found]
except ImportError:
    mt5 = None

_TERMINAL_EXECUTION_STATES = {"FILLED", "REJECTED"}
_BROKER_OFFSET_CONFIRMATION_ADVANCES = 2
_BROKER_OFFSET_MAX_SAMPLE_GAP_SECONDS = 5 * 60
_BROKER_OFFSET_MAX_PROGRESS_DRIFT_SECONDS = 30


@dataclass(frozen=True)
class _BrokerOffsetEvidence:
    candidate_seconds: int
    server_timestamp: float
    observed_at: float
    consecutive_advances: int = 0


def _namedtuple_dict(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    raw = value._asdict() if hasattr(value, "_asdict") else {"value": value}
    return {
        key: (
            item._asdict()
            if hasattr(item, "_asdict")
            else item
        )
        for key, item in raw.items()
    }


def _mt5_comment(value: str) -> str:
    """Keep comments inside the limit accepted by common MT5 servers."""
    # Some MetaTrader bridges accept a longer request comment but persist
    # only 16 characters.  Use the durable boundary for deterministic
    # read-after-write reconciliation.
    return str(value)[:16]


def _broker_result_ticket(value: Any, field: str) -> int:
    """Read a positive broker ticket from a namedtuple or durable JSON."""
    raw = (
        value.get(field, 0)
        if isinstance(value, Mapping)
        else getattr(value, field, 0)
    )
    try:
        ticket = int(raw or 0)
    except (TypeError, ValueError):
        return 0
    return max(0, ticket)


def _serialized_mt5_call(method: Any) -> Any:
    """Serialize access to MetaTrader5's process-global IPC connection."""
    @wraps(method)
    def wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            return method(self, *args, **kwargs)
    return wrapped


def _deal_net(deal: Any) -> float:
    return float(
        getattr(deal, "profit", 0.0)
        + getattr(deal, "commission", 0.0)
        + getattr(deal, "swap", 0.0)
        + getattr(deal, "fee", 0.0)
    )


def _deal_pnl_breakdown(deals: list[Any]) -> dict[str, float]:
    """Return an auditable gross-to-net PnL bridge for MT5 deals."""
    gross = sum(float(getattr(deal, "profit", 0.0) or 0.0) for deal in deals)
    commission = sum(
        float(getattr(deal, "commission", 0.0) or 0.0)
        for deal in deals
    )
    swap = sum(float(getattr(deal, "swap", 0.0) or 0.0) for deal in deals)
    fee = sum(float(getattr(deal, "fee", 0.0) or 0.0) for deal in deals)
    transaction_costs = commission + swap + fee
    return {
        "gross_realized_pnl": gross,
        "commission": commission,
        "swap": swap,
        "fee": fee,
        "transaction_costs": transaction_costs,
        "realized_pnl": gross + transaction_costs,
    }


def _deal_time_msc(deal: Any) -> int:
    """Return MT5's immutable deal clock in milliseconds when available."""
    try:
        raw_milliseconds = int(getattr(deal, "time_msc", 0) or 0)
    except (TypeError, ValueError, OverflowError):
        raw_milliseconds = 0
    if raw_milliseconds > 0:
        return raw_milliseconds
    try:
        raw_seconds = int(getattr(deal, "time", 0) or 0)
    except (TypeError, ValueError, OverflowError):
        raw_seconds = 0
    return max(0, raw_seconds * 1_000)


def _latest_deal(deals: list[Any]) -> Any:
    """Select deterministically; MT5 history ordering is not a contract."""
    return max(
        deals,
        key=lambda deal: (
            _deal_time_msc(deal),
            int(getattr(deal, "ticket", 0) or 0),
        ),
    )


def _closed_position_outcome(
    deals: list[Any],
    exit_types: set[int],
    broker_time_offset_seconds: int = 0,
) -> dict[str, Any] | None:
    """Summarize a fully closed MT5 position from its immutable deal history."""
    exit_deals = [
        deal
        for deal in deals
        if int(getattr(deal, "entry", -1)) in exit_types
    ]
    if not exit_deals:
        return None
    latest_exit_deal = _latest_deal(exit_deals)
    raw_exit_time_msc = _deal_time_msc(latest_exit_deal)
    exit_time_msc = (
        raw_exit_time_msc - (int(broker_time_offset_seconds) * 1_000)
        if raw_exit_time_msc > 0
        else None
    )
    if exit_time_msc is not None and exit_time_msc <= 0:
        exit_time_msc = None
    exit_time = (
        exit_time_msc // 1_000
        if exit_time_msc is not None and exit_time_msc > 0
        else None
    )
    exit_volume = sum(
        max(0.0, float(getattr(deal, "volume", 0.0)))
        for deal in exit_deals
    )
    if exit_volume > 0:
        exit_price = sum(
            float(getattr(deal, "price", 0.0))
            * max(0.0, float(getattr(deal, "volume", 0.0)))
            for deal in exit_deals
        ) / exit_volume
    else:
        exit_price = float(getattr(latest_exit_deal, "price", 0.0))
    pnl = _deal_pnl_breakdown(deals)
    exit_reason_codes = sorted({
        int(getattr(deal, "reason", -1))
        for deal in exit_deals
    })
    outcome = {
        **pnl,
        "transaction_cost_breakdown": {
            "commission": pnl["commission"],
            "swap": pnl["swap"],
            "fee": pnl["fee"],
            "total": pnl["transaction_costs"],
        },
        "exit_price": exit_price,
        "exit_deal_count": len(exit_deals),
        "exit_reason_codes": exit_reason_codes,
        "last_exit_reason_code": int(
            getattr(latest_exit_deal, "reason", -1)
        ),
    }
    if exit_time_msc is not None and exit_time is not None:
        outcome["exit_time_msc"] = exit_time_msc
        outcome["exit_time"] = exit_time
    return outcome


def _normalize_volume(raw: float, minimum: float, maximum: float, step: float) -> float:
    if raw + 1e-12 < minimum:
        return 0.0
    safe_step = step if step > 0 else minimum
    capped = min(raw, maximum)
    units = math.floor((capped + 1e-12) / safe_step)
    normalized = units * safe_step
    if normalized + 1e-12 < minimum:
        return 0.0
    decimals = max(0, min(8, len(f"{safe_step:.8f}".rstrip("0").split(".")[-1])))
    return round(normalized, decimals)


def _effective_risk_reward(
    direction: str,
    entry: float,
    stop_loss: float,
    take_profit: float | None,
) -> float | None:
    """Return executable reward/risk geometry, or ``None`` when invalid."""
    if take_profit is None:
        return None
    risk = entry - stop_loss if direction == "buy" else stop_loss - entry
    reward = take_profit - entry if direction == "buy" else entry - take_profit
    if not all(math.isfinite(value) for value in (risk, reward)):
        return None
    if risk <= 0 or reward <= 0:
        return None
    return reward / risk


def _worst_case_entry(
    direction: str,
    quoted_entry: float,
    point: float,
    deviation_points: int,
) -> float:
    """Adverse fill used by both sizing and the final R:R gate."""
    slippage = max(0.0, point) * max(0, deviation_points)
    return quoted_entry + slippage if direction == "buy" else quoted_entry - slippage


def _risk_reward_reasons(
    direction: str,
    entry: float,
    stop_loss: float,
    take_profit: float | None,
    minimum: float,
) -> list[str]:
    ratio = _effective_risk_reward(direction, entry, stop_loss, take_profit)
    if ratio is None:
        return ["INVALID_RISK_REWARD_GEOMETRY"]
    if ratio + 1e-9 < minimum:
        return ["EFFECTIVE_RISK_REWARD_BELOW_MINIMUM"]
    return []


def _final_cash_risk_reasons(
    stop_profit: float | None,
    equity: float,
    risk_fraction: float,
) -> tuple[list[str], float | None, float]:
    risk_budget = max(0.0, equity * risk_fraction)
    if (
        stop_profit is None
        or not math.isfinite(float(stop_profit))
        or not math.isfinite(equity)
        or equity <= 0
        or risk_budget <= 0
    ):
        return ["FINAL_STOP_RISK_CALCULATION_FAILED"], None, risk_budget
    stop_risk = abs(float(stop_profit))
    tolerance = max(0.01, risk_budget * 0.005)
    reasons = (
        ["FINAL_STOP_RISK_EXCEEDS_CURRENT_BUDGET"]
        if stop_risk > risk_budget + tolerance
        else []
    )
    return reasons, stop_risk, risk_budget


def _round_target_away_from_entry(
    direction: str,
    target: float,
    price_step: float,
    digits: int,
) -> float:
    """Round TP outwards so broker precision cannot reduce the minimum R:R."""
    if price_step <= 0:
        return round(target, digits)
    units = target / price_step
    rounded_units = math.ceil(units - 1e-12) if direction == "buy" else math.floor(units + 1e-12)
    return round(rounded_units * price_step, digits)


class _SmokeTestFailure(RuntimeError):
    """A safe, user-facing diagnostic failure code."""


class Mt5Client:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.logger = get_logger(__name__)
        self._lock = RLock()
        self._smoke_lock = Lock()
        self._connected = False
        # MetaTrader5's Python extension can block for the full IPC timeout
        # when the terminal is half-updated, offline, or waiting for a broker
        # login.  Remember that failure briefly so dashboard/API polling does
        # not start a fresh blocking initialize call on every request.
        self._last_connect_failure_at: float | None = None
        self._last_connect_failure_reason: str | None = None
        self._detected_server_time_offset_seconds: int | None = None
        self._broker_offset_evidence: dict[str, _BrokerOffsetEvidence] = {}
        self._execution_ledger: ExecutionLedger | None = None

    def _connect_failure_cooldown_seconds(self) -> float:
        """Return a bounded retry cooldown for transient MT5 failures.

        The optional setting is deliberately read defensively because many
        unit fixtures provide a small ``SimpleNamespace`` instead of the full
        Pydantic Settings object.
        """
        try:
            value = float(
                getattr(self.settings, "mt5_connect_failure_cooldown_seconds", 30.0)
            )
        except (TypeError, ValueError):
            value = 30.0
        return max(0.0, min(300.0, value))

    def _remember_connect_failure(self, reason: str | None) -> None:
        self._connected = False
        self._last_connect_failure_at = monotonic()
        self._last_connect_failure_reason = reason or "MT5_UNAVAILABLE"
        # A failed initialize may leave a stale process-global IPC handle.  A
        # best-effort shutdown makes the next post-cooldown attempt start from
        # a clean state without turning cleanup errors into new failures.
        try:
            if mt5 is not None:
                mt5.shutdown()
        except (AttributeError, OSError, RuntimeError, TypeError):
            pass

    def connection_status(self) -> dict[str, Any]:
        """Return cached MT5 connectivity without touching the IPC channel.

        This is intentionally non-blocking: it is safe for the health endpoint
        and exposes the last observed broker error while the terminal is down.
        It is telemetry only and never grants execution authority.
        """
        failure_at = self._last_connect_failure_at
        if self._connected:
            return {"status": "connected", "reason": None, "retryAfterSeconds": 0}
        if failure_at is None:
            return {"status": "not_checked", "reason": None, "retryAfterSeconds": 0}
        remaining = max(
            0.0,
            self._connect_failure_cooldown_seconds() - (monotonic() - failure_at),
        )
        return {
            "status": "unavailable",
            "reason": self._last_connect_failure_reason or "MT5_UNAVAILABLE",
            "retryAfterSeconds": round(remaining, 3),
        }

    def _ledger(self) -> ExecutionLedger:
        if self._execution_ledger is None:
            path = getattr(
                self.settings,
                "execution_ledger_path",
                Path.cwd() / "storage" / "execution-ledger.sqlite3",
            )
            self._execution_ledger = ExecutionLedger(path)
        return self._execution_ledger

    def _authorization(
        self,
        order: OrderRequest,
    ) -> tuple[dict[str, Any] | None, list[str]]:
        return verify_risk_authorization(
            order,
            self.settings.api_internal_secret,
            self.settings.trading_mode,
        )

    def _magic_for_strategy(self, strategy: str) -> int:
        """Return a stable, strategy-local MT5 magic number.

        The Unified candidate is an explicitly Demo-only observation cohort.
        Give it a separate magic so closed legacy/fast/RL deals do not become
        false candidate drawdown or consecutive-loss evidence.  The getattr
        fallback preserves compatibility with old test fixtures and configs.
        """
        if strategy == "unified_candidate":
            return int(
                getattr(
                    self.settings,
                    "unified_candidate_mt5_magic",
                    self.settings.mt5_magic,
                )
            )
        if strategy == "unified_learning_canary":
            return int(
                getattr(
                    self.settings,
                    "unified_learning_canary_mt5_magic",
                    115201,
                )
            )
        return int(self.settings.mt5_magic)

    def _candidate_research_cohort_key(self) -> str:
        return (
            "unified_candidate:"
            f"{self._magic_for_strategy('unified_candidate')}"
        )

    def _candidate_research_epoch(self) -> dict[str, Any] | None:
        """Read the durable candidate epoch only for full production config.

        A number of narrow unit fixtures intentionally provide just the MT5
        attributes they exercise.  Requiring an explicit ledger path keeps
        those fixtures isolated from the workstation's production SQLite
        file while the real Settings object always supplies the path.
        """
        if not hasattr(self.settings, "execution_ledger_path"):
            return None
        return self._ledger().latest_research_session_epoch(
            self._candidate_research_cohort_key()
        )

    def _is_unified_candidate_position(self, position: Any) -> bool:
        """Recognize the new candidate cohort and safe legacy open positions."""
        position_magic = int(getattr(position, "magic", 0))
        if position_magic == self._magic_for_strategy("unified_candidate"):
            # The dedicated magic is sufficient ownership evidence even if a
            # broker truncated the comment.
            return True
        if position_magic != int(self.settings.mt5_magic):
            return False
        comment = str(getattr(position, "comment", "")).lower()
        return comment.startswith("u5-") or comment.startswith("unified-demo")

    def _is_learning_canary_position(self, position: Any) -> bool:
        """Canary ownership is exact-magic only; no legacy adoption exists."""
        return int(getattr(position, "magic", 0)) == self._magic_for_strategy(
            "unified_learning_canary"
        )

    def _strategy_position_reasons(
        self,
        strategy: str,
        broker_symbol: str,
    ) -> list[str]:
        """Prevent accidental same-symbol pyramiding by the demo candidate."""
        if strategy not in {"unified_candidate", "unified_learning_canary"}:
            return []
        try:
            positions = mt5.positions_get(symbol=broker_symbol)
        except (OSError, RuntimeError):
            return ["UNIFIED_CANDIDATE_POSITION_STATE_UNAVAILABLE"]
        if positions is None:
            return ["UNIFIED_CANDIDATE_POSITION_STATE_UNAVAILABLE"]
        owns_symbol = any(
            self._is_unified_candidate_position(position)
            if strategy == "unified_candidate"
            else self._is_learning_canary_position(position)
            for position in positions
        )
        return (
            [
                "UNIFIED_CANDIDATE_SYMBOL_POSITION_ALREADY_OPEN"
                if strategy == "unified_candidate"
                else "UNIFIED_LEARNING_CANARY_SYMBOL_POSITION_ALREADY_OPEN"
            ]
            if owns_symbol
            else []
        )

    def _available(self) -> tuple[bool, str | None]:
        if not self.settings.mt5_enabled:
            return False, "MT5_DISABLED"
        if mt5 is None:
            return False, "MT5_PACKAGE_OR_WINDOWS_TERMINAL_UNAVAILABLE"
        return True, None

    def _actual_demo_account_block_reason(self) -> str | None:
        """Re-check the connected account immediately before a mutation.

        ``connect`` validates the account too, but MT5's connection is
        process-global and a terminal login can change after that check.  A
        second fail-closed check prevents a Demo-only close/protection request
        from reaching an account that was switched to Live in the interim.
        """
        try:
            account = mt5.account_info()
        except (AttributeError, OSError, RuntimeError, TypeError):
            return "MT5_ACCOUNT_UNAVAILABLE"
        if account is None:
            return "MT5_ACCOUNT_UNAVAILABLE"
        demo_mode = getattr(mt5, "ACCOUNT_TRADE_MODE_DEMO", None)
        if demo_mode is None:
            return "MT5_ACCOUNT_MODE_UNAVAILABLE"
        if getattr(account, "trade_mode", None) != demo_mode:
            return "ACTUAL_MT5_ACCOUNT_NOT_DEMO"
        return None

    def connect(self) -> tuple[bool, str | None]:
        with self._lock:
            available, reason = self._available()
            if not available:
                return False, reason
            if self._last_connect_failure_at is not None:
                elapsed = monotonic() - self._last_connect_failure_at
                cooldown = self._connect_failure_cooldown_seconds()
                if elapsed < cooldown:
                    return False, self._last_connect_failure_reason or "MT5_UNAVAILABLE"
            if self._connected:
                try:
                    account = mt5.account_info()
                except (AttributeError, OSError, RuntimeError, TypeError):
                    account = None
                if account is not None:
                    actual_demo = (
                        getattr(account, "trade_mode", None)
                        == mt5.ACCOUNT_TRADE_MODE_DEMO
                    )
                    mode_reason = self.settings.account_mode_block_reason(actual_demo)
                    if mode_reason is None:
                        return True, None
                self._connected = False
                self._remember_connect_failure("MT5_ACCOUNT_UNAVAILABLE")
            try:
                connect_timeout_ms = int(
                    getattr(
                        self.settings,
                        "mt5_connect_timeout_ms",
                        self.settings.mt5_timeout_ms,
                    )
                )
            except (AttributeError, TypeError, ValueError):
                connect_timeout_ms = int(self.settings.mt5_timeout_ms)
            connect_timeout_ms = max(1_000, min(60_000, connect_timeout_ms))
            initialized = mt5.initialize(
                path=self.settings.mt5_path,
                login=self.settings.mt5_login,
                password=self.settings.mt5_password,
                server=self.settings.mt5_server,
                timeout=connect_timeout_ms,
            )
            if not initialized:
                failure = str(mt5.last_error())
                self._remember_connect_failure(failure)
                return False, failure
            account = mt5.account_info()
            if account is None:
                failure = "MT5_ACCOUNT_UNAVAILABLE"
                self._remember_connect_failure(failure)
                return False, failure
            actual_demo = (
                getattr(account, "trade_mode", None)
                == mt5.ACCOUNT_TRADE_MODE_DEMO
            )
            mode_reason = self.settings.account_mode_block_reason(actual_demo)
            if mode_reason is not None:
                mt5.shutdown()
                return False, mode_reason
            self._connected = True
            self._last_connect_failure_at = None
            self._last_connect_failure_reason = None
            return True, None

    def _resolve_symbol(self, symbol: str) -> tuple[Any | None, str | None]:
        requested = symbol.upper().strip()
        exact = mt5.symbol_info(requested)
        if exact is not None:
            mt5.symbol_select(exact.name, True)
            return exact, exact.name
        candidates = [
            item
            for item in (mt5.symbols_get() or [])
            if item.name.upper().startswith(requested)
        ]
        candidates.sort(
            key=lambda item: (
                not bool(getattr(item, "visible", False)),
                len(item.name),
                item.name,
            )
        )
        if not candidates:
            return None, None
        selected = candidates[0]
        if not mt5.symbol_select(selected.name, True):
            return None, None
        return mt5.symbol_info(selected.name) or selected, selected.name

    @staticmethod
    def _infer_server_time_offset_seconds(
        server_timestamp: float,
        local_timestamp: float,
    ) -> int | None:
        """Infer a plausible broker clock offset from a live tick.

        A valid broker offset is constrained to a 30-minute timezone step and
        the tick must be within two minutes of that offset.  Stale weekend
        quotes therefore do not get mistaken for a timezone conversion.
        """
        if not math.isfinite(server_timestamp) or server_timestamp <= 0:
            return None
        if not math.isfinite(local_timestamp) or local_timestamp <= 0:
            return None
        delta = server_timestamp - local_timestamp
        half_hour = 30 * 60
        candidate = int(round(delta / half_hour) * half_hour)
        if abs(candidate) > 14 * 60 * 60:
            return None
        if abs(delta - candidate) > 120:
            return None
        return candidate

    def _observe_server_time_offset(
        self,
        broker_symbol: str,
        server_timestamp: float,
        observed_at: float,
    ) -> None:
        """Commit an inferred offset only after a live clock advances stably.

        A single timestamp cannot distinguish a genuine server-clock offset
        from a frozen quote whose age happens to be an exact 30-minute step.
        Evidence is therefore tracked per symbol and must advance in step with
        the local clock twice before it can change the process-wide offset.
        Frozen weekend/market-closed quotes never advance and consequently
        preserve the last confirmed offset (or leave automatic detection at
        zero when no valid evidence has ever been observed).
        """
        candidate = self._infer_server_time_offset_seconds(
            server_timestamp,
            observed_at,
        )
        if candidate is None:
            return

        key = broker_symbol or "__unknown__"
        previous = self._broker_offset_evidence.get(key)
        if previous is None:
            self._broker_offset_evidence[key] = _BrokerOffsetEvidence(
                candidate_seconds=candidate,
                server_timestamp=server_timestamp,
                observed_at=observed_at,
            )
            return

        # Re-reading the same terminal quote is not fresh evidence.  In
        # particular, do not replace the pending candidate as local time moves
        # through subsequent half-hour boundaries while a market is closed.
        if server_timestamp <= previous.server_timestamp:
            return

        local_progress = observed_at - previous.observed_at
        server_progress = server_timestamp - previous.server_timestamp
        evidence_is_continuous = (
            0 < local_progress <= _BROKER_OFFSET_MAX_SAMPLE_GAP_SECONDS
            and abs(server_progress - local_progress)
            <= _BROKER_OFFSET_MAX_PROGRESS_DRIFT_SECONDS
        )
        if (
            candidate != previous.candidate_seconds
            or not evidence_is_continuous
        ):
            self._broker_offset_evidence[key] = _BrokerOffsetEvidence(
                candidate_seconds=candidate,
                server_timestamp=server_timestamp,
                observed_at=observed_at,
            )
            return

        evidence = _BrokerOffsetEvidence(
            candidate_seconds=candidate,
            server_timestamp=server_timestamp,
            observed_at=observed_at,
            consecutive_advances=previous.consecutive_advances + 1,
        )
        self._broker_offset_evidence[key] = evidence
        if (
            evidence.consecutive_advances
            < _BROKER_OFFSET_CONFIRMATION_ADVANCES
        ):
            return
        if candidate != self._detected_server_time_offset_seconds:
            log_event(
                self.logger,
                "mt5_server_time_offset_detected",
                offset_seconds=candidate,
                evidence_symbol=key,
                confirmation_advances=evidence.consecutive_advances,
            )
        self._detected_server_time_offset_seconds = candidate

    def _broker_time_offset_seconds(
        self,
        broker_symbol: str | None = None,
        tick: Any | None = None,
    ) -> int:
        """Resolve the terminal clock offset using explicit, live, then fallback evidence.

        Although the MT5 Python documentation describes epoch values as UTC,
        some terminal/broker combinations expose the broker's wall-clock as
        the numeric epoch.  CapitalXtend's running demo terminal is one such
        observable case: live ticks advance exactly three hours ahead of the
        host's UTC clock.  Treating those values as UTC creates future candles.

        An explicit operator setting always wins.  Otherwise a live tick can
        replace the configured fallback only after the existing multi-sample
        continuity checks confirm that it is a moving broker clock rather than
        a stale weekend quote.
        """
        configured = getattr(
            self.settings,
            "mt5_server_time_offset_seconds",
            None,
        )
        if configured is not None:
            return int(configured)

        observed_tick = tick
        if observed_tick is None and broker_symbol and mt5 is not None:
            try:
                observed_tick = mt5.symbol_info_tick(broker_symbol)
            except (OSError, RuntimeError):
                observed_tick = None
        if observed_tick is not None:
            raw_time = float(getattr(observed_tick, "time", 0) or 0)
            self._observe_server_time_offset(
                broker_symbol or "",
                raw_time,
                time.time(),
            )
        if self._detected_server_time_offset_seconds is not None:
            return self._detected_server_time_offset_seconds

        fallback = getattr(
            self.settings,
            "mt5_server_time_offset_fallback_seconds",
            None,
        )
        return int(fallback) if fallback is not None else 0

    @staticmethod
    def _normalized_epoch(raw: int | float, offset_seconds: int) -> int:
        return int(raw) - int(offset_seconds)

    @staticmethod
    def _us_dst_eet_offset_seconds(epoch: int | float) -> int:
        """Return CapitalXtend-style GMT+2/+3 server offset for a wall date.

        The broker changes its server clock with US daylight saving time:
        GMT+3 from the second Sunday in March through the first Sunday in
        November, and GMT+2 otherwise.  FX is closed during the ambiguous
        Sunday transition, so date-level boundaries are sufficient for the
        market observations handled here.
        """
        wall = datetime.fromtimestamp(float(epoch), timezone.utc)

        def sunday(year: int, month: int, ordinal: int) -> datetime:
            first = datetime(year, month, 1, tzinfo=timezone.utc)
            days_to_sunday = (6 - first.weekday()) % 7
            return first + timedelta(
                days=days_to_sunday + ((ordinal - 1) * 7),
            )

        start = sunday(wall.year, 3, 2)
        end = sunday(wall.year, 11, 1)
        return 10_800 if start.date() <= wall.date() < end.date() else 7_200

    def _broker_offset_for_epoch(
        self,
        epoch: int | float,
        current_offset_seconds: int,
    ) -> int:
        schedule = str(
            getattr(self.settings, "mt5_server_time_schedule", "fixed")
        ).strip().lower()
        if schedule == "us_dst_eet":
            return self._us_dst_eet_offset_seconds(epoch)
        return int(current_offset_seconds)

    @_serialized_mt5_call
    def account(self) -> dict[str, Any]:
        ok, reason = self.connect()
        if not ok:
            return {"available": False, "reason": reason}
        info = mt5.account_info()
        is_demo = info.trade_mode == mt5.ACCOUNT_TRADE_MODE_DEMO
        return {
            "available": True,
            "login": info.login,
            "balance": info.balance,
            "equity": info.equity,
            "currency": info.currency,
            "trade_mode": "demo" if is_demo else "live",
            "configured_mode": self.settings.trading_mode,
        }

    @_serialized_mt5_call
    def daily_account_pnl(
        self,
        account_day: date | None = None,
    ) -> dict[str, Any]:
        """Return one completed MT5 broker-calendar day's immutable PnL.

        The report is derived from deal history, never from application Trade
        rows.  Broker wall-clock offsets are resolved independently at both
        day boundaries so DST transition days remain 23/25 hours when needed.
        """
        ok, reason = self.connect()
        if not ok:
            return {
                "schemaVersion": "mt5-account-daily-pnl-v1",
                "available": False,
                "reason": reason or "MT5_UNAVAILABLE",
                "source": "mt5_immutable_deal_history",
            }
        account = mt5.account_info()
        if account is None:
            return {
                "schemaVersion": "mt5-account-daily-pnl-v1",
                "available": False,
                "reason": "MT5_ACCOUNT_UNAVAILABLE",
                "source": "mt5_immutable_deal_history",
            }

        now = datetime.now(timezone.utc)
        current_offset = self._broker_time_offset_seconds()
        now_offset = self._broker_offset_for_epoch(
            now.timestamp(),
            current_offset,
        )
        broker_local_now = now + timedelta(seconds=now_offset)
        selected_day = account_day or (broker_local_now.date() - timedelta(days=1))
        next_day = selected_day + timedelta(days=1)
        raw_start_epoch = datetime(
            selected_day.year,
            selected_day.month,
            selected_day.day,
            tzinfo=timezone.utc,
        ).timestamp()
        raw_end_epoch = datetime(
            next_day.year,
            next_day.month,
            next_day.day,
            tzinfo=timezone.utc,
        ).timestamp()

        def broker_wall_epoch_to_utc(
            broker_wall_epoch: float,
        ) -> tuple[float, int]:
            """Solve UTC = broker-wall - offset(UTC), including DST days."""
            candidate_utc = broker_wall_epoch - current_offset
            resolved_offset = current_offset
            for _ in range(6):
                resolved_offset = self._broker_offset_for_epoch(
                    candidate_utc,
                    current_offset,
                )
                updated_utc = broker_wall_epoch - resolved_offset
                if abs(updated_utc - candidate_utc) < 0.001:
                    candidate_utc = updated_utc
                    break
                candidate_utc = updated_utc
            return candidate_utc, resolved_offset

        start_utc_epoch, start_offset = broker_wall_epoch_to_utc(
            raw_start_epoch,
        )
        end_utc_epoch, end_offset = broker_wall_epoch_to_utc(
            raw_end_epoch,
        )
        complete = now.timestamp() >= end_utc_epoch

        def utc_iso(epoch_seconds: float) -> str:
            return (
                datetime.fromtimestamp(epoch_seconds, timezone.utc)
                .isoformat()
                .replace("+00:00", "Z")
            )

        account_day_payload = {
            "key": selected_day.isoformat(),
            "basis": "mt5_broker_server_calendar_day",
            "startUtc": utc_iso(start_utc_epoch),
            "endUtcExclusive": utc_iso(end_utc_epoch),
            "startBrokerOffsetSeconds": start_offset,
            "endBrokerOffsetSeconds": end_offset,
            "durationHours": (end_utc_epoch - start_utc_epoch) / 3_600,
            "complete": complete,
        }
        if not complete:
            return {
                "schemaVersion": "mt5-account-daily-pnl-v1",
                "available": False,
                "reason": "ACCOUNT_DAY_NOT_COMPLETE",
                "source": "mt5_immutable_deal_history",
                "generatedAt": now.isoformat().replace("+00:00", "Z"),
                "accountDay": account_day_payload,
            }

        # Query a padded interval, then enforce the normalized UTC boundaries
        # ourselves.  This remains correct whether a terminal interprets the
        # Python datetime arguments as UTC or as its shifted server clock.
        padding_seconds = 14 * 60 * 60
        query_start = datetime.fromtimestamp(
            min(raw_start_epoch, start_utc_epoch) - padding_seconds,
            timezone.utc,
        )
        query_end = datetime.fromtimestamp(
            max(raw_end_epoch, end_utc_epoch) + padding_seconds,
            timezone.utc,
        )
        try:
            queried_deals = list(mt5.history_deals_get(query_start, query_end) or [])
        except (AttributeError, TypeError, OSError, RuntimeError, ValueError):
            return {
                "schemaVersion": "mt5-account-daily-pnl-v1",
                "available": False,
                "reason": "MT5_DEAL_HISTORY_UNAVAILABLE",
                "source": "mt5_immutable_deal_history",
                "generatedAt": now.isoformat().replace("+00:00", "Z"),
                "accountDay": account_day_payload,
            }

        def normalized_deal_milliseconds(deal: Any) -> int | None:
            raw_milliseconds = _deal_time_msc(deal)
            if raw_milliseconds <= 0:
                return None
            normalized_epoch, _ = broker_wall_epoch_to_utc(
                raw_milliseconds / 1_000,
            )
            normalized = round(normalized_epoch * 1_000)
            return normalized if normalized > 0 else None

        selected: list[tuple[Any, int]] = []
        missing_clock_count = 0
        for deal in queried_deals:
            normalized_milliseconds = normalized_deal_milliseconds(deal)
            if normalized_milliseconds is None:
                missing_clock_count += 1
                continue
            if (
                start_utc_epoch * 1_000
                <= normalized_milliseconds
                < end_utc_epoch * 1_000
            ):
                selected.append((deal, normalized_milliseconds))
        selected.sort(key=lambda item: (
            item[1],
            int(getattr(item[0], "ticket", 0) or 0),
        ))

        entry_in = {
            int(getattr(mt5, "DEAL_ENTRY_IN", 0)),
            int(getattr(mt5, "DEAL_ENTRY_INOUT", 2)),
        }
        entry_out = {
            int(getattr(mt5, "DEAL_ENTRY_OUT", 1)),
            int(getattr(mt5, "DEAL_ENTRY_OUT_BY", 3)),
            int(getattr(mt5, "DEAL_ENTRY_INOUT", 2)),
        }
        trade_entries = entry_in | entry_out

        def position_identifier(deal: Any) -> int:
            try:
                return max(0, int(getattr(deal, "position_id", 0) or 0))
            except (TypeError, ValueError, OverflowError):
                return 0

        daily_trade_rows = [
            (deal, milliseconds)
            for deal, milliseconds in selected
            if position_identifier(deal) > 0
            and int(getattr(deal, "entry", -1)) in trade_entries
        ]
        non_trading_rows = [
            (deal, milliseconds)
            for deal, milliseconds in selected
            if not (
                position_identifier(deal) > 0
                and int(getattr(deal, "entry", -1)) in trade_entries
            )
        ]
        day_position_ids = sorted({
            position_identifier(deal)
            for deal, _ in daily_trade_rows
            if position_identifier(deal) > 0
        })
        rows_by_position: dict[int, list[Any]] = {}
        for deal, _ in daily_trade_rows:
            rows_by_position.setdefault(position_identifier(deal), []).append(deal)

        base_magic = int(getattr(self.settings, "mt5_magic", 0) or 0)
        candidate_magic = int(
            getattr(self.settings, "unified_candidate_mt5_magic", base_magic)
            or 0
        )
        learning_canary_magic = int(
            getattr(self.settings, "unified_learning_canary_mt5_magic", 0)
            or 0
        )
        smoke_magic = int(
            getattr(self.settings, "demo_smoke_test_magic", 0)
            or 0
        )

        def owner_for_magic(magic: int | None) -> str:
            if magic is None:
                return "unattributed"
            if magic == candidate_magic and candidate_magic > 0:
                return "managed_unified_candidate"
            if magic == learning_canary_magic and learning_canary_magic > 0:
                return "managed_unified_learning_canary"
            if magic == base_magic and base_magic > 0:
                return "managed_application"
            if magic == smoke_magic and smoke_magic > 0:
                return "diagnostic_smoke"
            return "manual_or_external"

        def earliest_entry(deals: list[Any]) -> Any | None:
            entries = [
                deal for deal in deals
                if int(getattr(deal, "entry", -1)) in entry_in
            ]
            return _latest_deal(entries) if len(entries) == 1 else (
                min(entries, key=lambda deal: (
                    _deal_time_msc(deal),
                    int(getattr(deal, "ticket", 0) or 0),
                ))
                if entries
                else None
            )

        full_history_by_position: dict[int, list[Any] | None] = {}
        owner_by_position: dict[int, str] = {}
        for position_id in day_position_ids:
            try:
                full_history = list(
                    mt5.history_deals_get(position=position_id) or []
                )
                full_history_by_position[position_id] = full_history
            except (AttributeError, TypeError, OSError, RuntimeError, ValueError):
                full_history_by_position[position_id] = None
                full_history = []
            entry = earliest_entry(full_history or rows_by_position[position_id])
            try:
                entry_magic = (
                    int(getattr(entry, "magic", 0) or 0)
                    if entry is not None
                    else None
                )
            except (TypeError, ValueError, OverflowError):
                entry_magic = None
            owner_by_position[position_id] = owner_for_magic(entry_magic)

        daily_deals = [deal for deal, _ in daily_trade_rows]
        pnl = _deal_pnl_breakdown(daily_deals)
        net_trading_pnl = pnl["realized_pnl"]
        entry_deals = [
            deal for deal in daily_deals
            if int(getattr(deal, "entry", -1)) in entry_in
        ]
        exit_deals = [
            deal for deal in daily_deals
            if int(getattr(deal, "entry", -1)) in entry_out
        ]
        entry_volume = sum(
            max(0.0, float(getattr(deal, "volume", 0.0) or 0.0))
            for deal in entry_deals
        )
        exit_volume = sum(
            max(0.0, float(getattr(deal, "volume", 0.0) or 0.0))
            for deal in exit_deals
        )

        cumulative = 0.0
        complete_curve: list[dict[str, Any]] = []
        for deal, milliseconds in daily_trade_rows:
            cumulative += _deal_pnl_breakdown([deal])["realized_pnl"]
            complete_curve.append({
                "timestamp": utc_iso(milliseconds / 1_000),
                "cumulativeNetPnl": cumulative,
            })

        def bounded(values: list[dict[str, Any]], limit: int = 500) -> list[dict[str, Any]]:
            if len(values) <= limit:
                return values
            indices = sorted({
                round(index * (len(values) - 1) / (limit - 1))
                for index in range(limit)
            })
            return [values[index] for index in indices]

        try:
            open_positions = list(mt5.positions_get() or [])
            open_position_ids = {
                int(
                    getattr(position, "identifier", 0)
                    or getattr(position, "ticket", 0)
                    or 0
                )
                for position in open_positions
            }
        except (AttributeError, TypeError, OSError, RuntimeError, ValueError):
            open_position_ids = set()

        closed_rows: list[dict[str, Any]] = []
        full_history_unavailable = 0
        for position_id in day_position_ids:
            full_history = full_history_by_position[position_id]
            if full_history is None:
                full_history_unavailable += 1
                continue
            full_trade_deals = [
                deal for deal in full_history
                if position_identifier(deal) == position_id
                and int(getattr(deal, "entry", -1)) in trade_entries
            ]
            full_exits = [
                deal for deal in full_trade_deals
                if int(getattr(deal, "entry", -1)) in entry_out
            ]
            if not full_exits or position_id in open_position_ids:
                continue
            latest_exit = _latest_deal(full_exits)
            latest_exit_milliseconds = normalized_deal_milliseconds(latest_exit)
            if (
                latest_exit_milliseconds is None
                or latest_exit_milliseconds < start_utc_epoch * 1_000
                or latest_exit_milliseconds >= end_utc_epoch * 1_000
            ):
                continue
            breakdown = _deal_pnl_breakdown(full_trade_deals)
            symbol = str(
                getattr(latest_exit, "symbol", "")
                or next((
                    str(getattr(deal, "symbol", "") or "")
                    for deal in full_trade_deals
                    if getattr(deal, "symbol", None)
                ), "")
                or "UNKNOWN"
            )
            closed_rows.append({
                "symbol": symbol,
                "closedAt": utc_iso(latest_exit_milliseconds / 1_000),
                "netPnl": breakdown["realized_pnl"],
                "volume": sum(
                    max(0.0, float(getattr(deal, "volume", 0.0) or 0.0))
                    for deal in full_exits
                ),
                "attribution": owner_by_position[position_id],
            })
        closed_rows.sort(key=lambda row: str(row["closedAt"]))
        wins = sum(1 for row in closed_rows if float(row["netPnl"]) > 0)
        losses = sum(1 for row in closed_rows if float(row["netPnl"]) < 0)
        breakeven = len(closed_rows) - wins - losses
        gross_wins = sum(
            float(row["netPnl"]) for row in closed_rows
            if float(row["netPnl"]) > 0
        )
        gross_losses = abs(sum(
            float(row["netPnl"]) for row in closed_rows
            if float(row["netPnl"]) < 0
        ))
        best = max(closed_rows, key=lambda row: float(row["netPnl"]), default=None)
        worst = min(closed_rows, key=lambda row: float(row["netPnl"]), default=None)

        symbol_totals: dict[str, dict[str, Any]] = {}
        owner_totals: dict[str, dict[str, Any]] = {}
        for deal, _ in daily_trade_rows:
            symbol = str(getattr(deal, "symbol", "") or "UNKNOWN")
            entry = int(getattr(deal, "entry", -1))
            volume = max(0.0, float(getattr(deal, "volume", 0.0) or 0.0))
            contribution = _deal_pnl_breakdown([deal])["realized_pnl"]
            symbol_row = symbol_totals.setdefault(symbol, {
                "symbol": symbol,
                "netTradingPnl": 0.0,
                "dealCount": 0,
                "entryVolume": 0.0,
                "exitVolume": 0.0,
            })
            symbol_row["netTradingPnl"] += contribution
            symbol_row["dealCount"] += 1
            if entry in entry_in:
                symbol_row["entryVolume"] += volume
            if entry in entry_out:
                symbol_row["exitVolume"] += volume
            owner = owner_by_position[position_identifier(deal)]
            owner_row = owner_totals.setdefault(owner, {
                "owner": owner,
                "netTradingPnl": 0.0,
                "dealCount": 0,
            })
            owner_row["netTradingPnl"] += contribution
            owner_row["dealCount"] += 1

        actual_demo_mode = getattr(mt5, "ACCOUNT_TRADE_MODE_DEMO", None)
        actual_real_mode = getattr(mt5, "ACCOUNT_TRADE_MODE_REAL", None)
        trade_mode_value = getattr(account, "trade_mode", None)
        trade_mode = (
            "demo" if actual_demo_mode is not None and trade_mode_value == actual_demo_mode
            else "live" if actual_real_mode is not None and trade_mode_value == actual_real_mode
            else "unknown"
        )
        account_key = hashlib.sha256(
            (
                f"{getattr(account, 'login', '')}|"
                f"{getattr(account, 'currency', '')}|{trade_mode_value}"
            ).encode("utf-8")
        ).hexdigest()[:24]
        balance = float(getattr(account, "balance", 0.0) or 0.0)
        equity = float(getattr(account, "equity", 0.0) or 0.0)
        floating_raw = getattr(account, "profit", None)
        floating_pnl = (
            float(floating_raw)
            if isinstance(floating_raw, (int, float))
            and math.isfinite(float(floating_raw))
            else None
        )
        cash_flow_net = _deal_pnl_breakdown(
            [deal for deal, _ in non_trading_rows]
        )["realized_pnl"]
        return {
            "schemaVersion": "mt5-account-daily-pnl-v1",
            "available": True,
            "source": "mt5_immutable_deal_history",
            "generatedAt": now.isoformat().replace("+00:00", "Z"),
            "account": {
                "accountKey": account_key,
                "currency": str(getattr(account, "currency", "") or ""),
                "tradeMode": trade_mode,
            },
            "accountDay": account_day_payload,
            "pnl": {
                "grossProfit": pnl["gross_realized_pnl"],
                "commission": pnl["commission"],
                "swap": pnl["swap"],
                "fee": pnl["fee"],
                "netTradingPnl": net_trading_pnl,
            },
            "metrics": {
                "closedPositions": len(closed_rows),
                "wins": wins,
                "losses": losses,
                "breakeven": breakeven,
                "winRate": wins / len(closed_rows) if closed_rows else None,
                "profitFactor": gross_wins / gross_losses if gross_losses > 0 else None,
                "totalVolume": sum(float(row["volume"]) for row in closed_rows),
                "best": best,
                "worst": worst,
                "averageR": None,
                "initialRiskCoverage": {
                    "coveredClosedPositions": 0,
                    "totalClosedPositions": len(closed_rows),
                    "ratio": 0.0,
                },
            },
            "activity": {
                "dealCount": len(daily_trade_rows),
                "entryDealCount": len(entry_deals),
                "exitDealCount": len(exit_deals),
                "affectedPositions": len(day_position_ids),
                "entryVolume": entry_volume,
                "exitVolume": exit_volume,
            },
            "curve": bounded(complete_curve),
            "closedPositionSeries": bounded(closed_rows),
            "symbolBreakdown": sorted(
                symbol_totals.values(),
                key=lambda row: str(row["symbol"]),
            ),
            "attribution": sorted(
                owner_totals.values(),
                key=lambda row: str(row["owner"]),
            ),
            "nonTradingCashFlow": {
                "dealCount": len(non_trading_rows),
                "netAmount": cash_flow_net,
                "excludedFromPnl": True,
            },
            "accountSnapshot": {
                "balance": balance,
                "equity": equity,
                "floatingPnl": floating_pnl,
                "observedAt": now.isoformat().replace("+00:00", "Z"),
                "scope": "current_snapshot_not_account_day_close",
            },
            "integrity": {
                "immutableMt5DealHistory": True,
                "accountWideIncludesManualTrades": True,
                "entryAndExitCostsIncludedWhenPosted": True,
                "nonTradingCashFlowExcluded": True,
                "noMongoTradeReconstruction": True,
                "ticketsAndLoginExcluded": True,
                "curveSourcePointCount": len(complete_curve),
                "curvePointCount": len(bounded(complete_curve)),
                "curveTruncated": len(complete_curve) > 500,
                "closedPositionSourceCount": len(closed_rows),
                "closedPositionPointCount": len(bounded(closed_rows)),
                "closedPositionTruncated": len(closed_rows) > 500,
                "positionHistoryUnavailableCount": full_history_unavailable,
                "queriedDealsMissingClock": missing_clock_count,
                "averageRUnavailableWithoutImmutableInitialRisk": True,
            },
        }

    @_serialized_mt5_call
    def reset_demo_research_session(self, action: str) -> dict[str, Any]:
        """Start a durable Unified-candidate Demo research session.

        The operation does not erase any deal, execution intent, audit event,
        model or raw risk evidence.  It only defines a new epoch from which
        the candidate lane's *soft* per-session counters are derived.  Total
        drawdown remains the unreset cohort drawdown and is still hard-gated.
        """
        if action != "demo_session_reset":
            raise ValueError("RESEARCH_SESSION_ACTION_INVALID")
        if str(getattr(self.settings, "trading_mode", "")).lower() != "demo":
            raise ValueError("SAFE_DEMO_RESET_CONFIGURED_DEMO_MODE_REQUIRED")
        if bool(getattr(self.settings, "live_trading_enabled", False)):
            raise ValueError("SAFE_DEMO_RESET_REQUIRES_LIVE_DISABLED")
        ok, reason = self.connect()
        if not ok:
            raise RuntimeError(
                f"SAFE_DEMO_RESET_ACCOUNT_UNAVAILABLE:{reason or 'UNKNOWN'}"
            )
        try:
            account = mt5.account_info()
        except (AttributeError, OSError, RuntimeError, TypeError) as error:
            raise RuntimeError(
                "SAFE_DEMO_RESET_ACCOUNT_UNAVAILABLE"
            ) from error
        if account is None:
            raise RuntimeError("SAFE_DEMO_RESET_ACCOUNT_UNAVAILABLE")
        demo_mode = getattr(mt5, "ACCOUNT_TRADE_MODE_DEMO", None)
        if (
            demo_mode is None
            or getattr(account, "trade_mode", None) != demo_mode
        ):
            raise ValueError("SAFE_DEMO_RESET_ACTUAL_MT5_DEMO_REQUIRED")
        try:
            raw_positions = mt5.positions_get()
        except (AttributeError, OSError, RuntimeError, TypeError) as error:
            raise RuntimeError(
                "SAFE_DEMO_RESET_POSITION_STATE_UNAVAILABLE"
            ) from error
        if raw_positions is None:
            raise RuntimeError("SAFE_DEMO_RESET_POSITION_STATE_UNAVAILABLE")
        positions = list(raw_positions)
        if positions:
            raise ValueError(
                f"SAFE_DEMO_RESET_REQUIRES_NO_OPEN_POSITIONS:{len(positions)}"
            )

        before = self.risk_snapshot("unified_candidate")
        if before.get("available") is not True:
            raise RuntimeError("SAFE_DEMO_RESET_RISK_SNAPSHOT_UNAVAILABLE")
        baseline_equity = float(before.get("strategyEquity", 0.0))
        if not math.isfinite(baseline_equity) or baseline_equity <= 0:
            raise RuntimeError("SAFE_DEMO_RESET_BASELINE_EQUITY_INVALID")
        started_at = datetime.now(timezone.utc).timestamp()
        raw_evidence = {
            "accountEquity": float(before.get("equity", 0.0)),
            "strategyEquity": baseline_equity,
            "rawBrokerDayDealCount": int(
                before.get("rawBrokerDayDealCount", 0)
            ),
            "rawBrokerTradesToday": int(
                before.get("rawBrokerTradesToday", 0)
            ),
            "rawBrokerRealizedPnlToday": float(
                before.get("rawBrokerRealizedPnlToday", 0.0)
            ),
            "rawCandidateTradesToday": int(
                before.get("rawTradesToday", before.get("tradesToday", 0))
            ),
            "rawCandidateConsecutiveLosses": int(
                before.get(
                    "rawConsecutiveLosses",
                    before.get("consecutiveLosses", 0),
                )
            ),
            "rawCandidateDailyDrawdown": float(
                before.get("rawDailyDrawdown", before.get("dailyDrawdown", 0.0))
            ),
            "rawCandidateTotalDrawdown": float(
                before.get("rawTotalDrawdown", before.get("totalDrawdown", 0.0))
            ),
            "candidateMagic": self._magic_for_strategy(
                "unified_candidate"
            ),
        }
        effective_trades_before = int(before.get("tradesToday", 0))
        effective_losses_before = int(
            before.get(
                "effectiveConsecutiveLosses",
                before.get("consecutiveLosses", 0),
            )
        )
        epoch = self._ledger().start_research_session_epoch(
            self._candidate_research_cohort_key(),
            baseline_equity,
            raw_evidence,
            action=action,
            started_at=started_at,
        )
        return {
            "contractVersion": "unified-demo-research-session-v1",
            "action": action,
            "strategy": "unified_candidate",
            "sessionEpoch": epoch,
            "effectiveSoftCounters": {
                "tradesToday": 0,
                "consecutiveLosses": 0,
            },
            "rawBrokerEvidenceBeforeReset": raw_evidence,
            "effectiveTradesTodayReset": True,
            "effectiveTradesTodayBeforeReset": effective_trades_before,
            "effectiveTradesTodayAfterReset": 0,
            "effectiveConsecutiveLossesReset": True,
            "effectiveConsecutiveLossesBeforeReset": effective_losses_before,
            "effectiveConsecutiveLossesAfterReset": 0,
            "rawBrokerHistoryPreserved": True,
            "drawdownEvidencePreserved": True,
            "dailyDrawdownReset": False,
            "totalDrawdownReset": False,
            "hardRiskGatesPreserved": True,
            "openPositionPolicy": "fail_closed_no_account_positions",
            "preserved": [
                "broker_deals_positions_and_trade_history",
                "execution_intents_idempotency_and_audit_chain",
                "raw_daily_and_total_drawdown_evidence",
                "model_quality_edge_freshness_spread_and_news_gates",
                "live_configuration_and_live_execution_block",
            ],
        }

    @_serialized_mt5_call
    def symbols(self) -> list[dict[str, Any]]:
        ok, reason = self.connect()
        if not ok:
            return [{"available": False, "reason": reason}]
        result: list[dict[str, Any]] = []
        observed_at = datetime.now(timezone.utc).isoformat()
        for canonical in sorted(self.settings.allowed_symbols):
            info, broker_symbol = self._resolve_symbol(canonical)
            if info is not None and broker_symbol is not None:
                offset_seconds = self._broker_time_offset_seconds(broker_symbol)
                result.append(
                    {
                        "symbol": canonical,
                        "brokerSymbol": broker_symbol,
                        "accountServer": self.settings.mt5_server,
                        "observedAt": observed_at,
                        "visible": bool(getattr(info, "visible", False)),
                        "digits": int(getattr(info, "digits", 0)),
                        "point": float(info.point),
                        "tickSize": float(
                            getattr(info, "trade_tick_size", 0.0)
                        ),
                        "tickValue": float(
                            getattr(info, "trade_tick_value", 0.0)
                        ),
                        "tickValueProfit": float(
                            getattr(info, "trade_tick_value_profit", 0.0)
                        ),
                        "tickValueLoss": float(
                            getattr(info, "trade_tick_value_loss", 0.0)
                        ),
                        "contractSize": float(
                            getattr(info, "trade_contract_size", 0.0)
                        ),
                        "volumeMin": float(info.volume_min),
                        "volumeMax": float(
                            getattr(info, "volume_max", info.volume_min)
                        ),
                        "volumeStep": float(info.volume_step),
                        "stopsLevel": int(
                            getattr(info, "trade_stops_level", 0)
                        ),
                        "freezeLevel": int(
                            getattr(info, "trade_freeze_level", 0)
                        ),
                        "tradeMode": int(getattr(info, "trade_mode", 0)),
                        "fillingMode": int(
                            getattr(info, "filling_mode", 0)
                        ),
                        "currencyBase": str(
                            getattr(info, "currency_base", "")
                        ),
                        "currencyProfit": str(
                            getattr(info, "currency_profit", "")
                        ),
                        "currencyMargin": str(
                            getattr(info, "currency_margin", "")
                        ),
                        "swapLong": float(getattr(info, "swap_long", 0.0)),
                        "swapShort": float(getattr(info, "swap_short", 0.0)),
                        "swapMode": int(getattr(info, "swap_mode", 0)),
                        "brokerTimeOffsetSeconds": offset_seconds,
                    }
                )
        return result

    @_serialized_mt5_call
    def tick(self, symbol: str) -> dict[str, Any]:
        ok, reason = self.connect()
        if not ok:
            return {"available": False, "reason": reason}
        info, broker_symbol = self._resolve_symbol(symbol)
        if info is None or broker_symbol is None:
            return {"available": False, "reason": "SYMBOL_NOT_AVAILABLE"}
        tick = mt5.symbol_info_tick(broker_symbol)
        if tick is None:
            return {"available": False, "reason": "SYMBOL_TICK_UNAVAILABLE"}
        spread_points = (tick.ask - tick.bid) / info.point if info.point else None
        offset_seconds = self._broker_time_offset_seconds(broker_symbol, tick)
        tick_offset_seconds = self._broker_offset_for_epoch(
            tick.time,
            offset_seconds,
        )
        return {
            "available": True,
            "symbol": symbol.upper(),
            "brokerSymbol": broker_symbol,
            "bid": tick.bid,
            "ask": tick.ask,
            "last": tick.last,
            "spreadPoints": spread_points,
            "timestamp": datetime.fromtimestamp(
                self._normalized_epoch(tick.time, tick_offset_seconds),
                timezone.utc,
            ).isoformat(),
            "brokerTimeOffsetSeconds": tick_offset_seconds,
        }

    @_serialized_mt5_call
    def ticks_from(
        self,
        symbol: str,
        from_timestamp: datetime,
        limit: int,
    ) -> list[dict[str, Any]]:
        """Return a bounded raw tick window with both broker and UTC clocks."""
        ok, reason = self.connect()
        if not ok:
            raise RuntimeError(reason)
        _, broker_symbol = self._resolve_symbol(symbol)
        if broker_symbol is None:
            raise RuntimeError("SYMBOL_NOT_AVAILABLE")
        aware_from = (
            from_timestamp.replace(tzinfo=timezone.utc)
            if from_timestamp.tzinfo is None
            else from_timestamp.astimezone(timezone.utc)
        )
        offset_seconds = self._broker_time_offset_seconds(broker_symbol)
        # This project preserves the terminal's raw clock domain internally
        # and normalizes observations only at the service boundary.
        broker_from = datetime.fromtimestamp(
            aware_from.timestamp()
            + self._broker_offset_for_epoch(
                aware_from.timestamp(),
                offset_seconds,
            ),
            timezone.utc,
        )
        values = mt5.copy_ticks_from(
            broker_symbol,
            broker_from,
            max(1, min(50_000, int(limit))),
            mt5.COPY_TICKS_ALL,
        )
        if values is None:
            return []
        result: list[dict[str, Any]] = []
        for tick in values:
            raw_time_msc = int(tick["time_msc"])
            tick_offset_seconds = self._broker_offset_for_epoch(
                raw_time_msc / 1000,
                offset_seconds,
            )
            normalized_time_msc = (
                raw_time_msc - tick_offset_seconds * 1000
            )
            bid = float(tick["bid"])
            ask = float(tick["ask"])
            if bid <= 0 or ask < bid:
                continue
            result.append(
                {
                    "timestamp": datetime.fromtimestamp(
                        normalized_time_msc / 1000,
                        timezone.utc,
                    ).isoformat(),
                    "sourceTimestamp": datetime.fromtimestamp(
                        normalized_time_msc / 1000,
                        timezone.utc,
                    ).isoformat(),
                    "brokerTimestamp": datetime.fromtimestamp(
                        raw_time_msc / 1000,
                        timezone.utc,
                    ).isoformat(),
                    "brokerTimeOffsetSeconds": tick_offset_seconds,
                    "brokerSymbol": broker_symbol,
                    "bid": bid,
                    "ask": ask,
                    "last": float(tick["last"]),
                    "volume": float(tick["volume"]),
                    "volumeReal": (
                        float(tick["volume_real"])
                        if "volume_real" in tick.dtype.names
                        else None
                    ),
                    "flags": int(tick["flags"]),
                }
            )
        return result

    @_serialized_mt5_call
    def candles(
        self,
        symbol: str,
        timeframe: str,
        limit: int,
        include_current: bool = False,
        start_pos: int = 0,
    ) -> list[dict[str, Any]]:
        if start_pos < 0:
            raise ValueError("START_POS_MUST_BE_NONNEGATIVE")
        ok, reason = self.connect()
        if not ok:
            raise RuntimeError(reason)
        timeframe_value = getattr(mt5, f"TIMEFRAME_{timeframe}", None)
        if timeframe_value is None:
            raise ValueError("UNSUPPORTED_TIMEFRAME")
        _, broker_symbol = self._resolve_symbol(symbol)
        if broker_symbol is None:
            raise RuntimeError("SYMBOL_NOT_AVAILABLE")
        rates = mt5.copy_rates_from_pos(
            broker_symbol,
            timeframe_value,
            start_pos + (0 if include_current else 1),
            limit,
        )
        if rates is None:
            return []
        offset_seconds = self._broker_time_offset_seconds(broker_symbol)
        result: list[dict[str, Any]] = []
        for rate in rates:
            raw_timestamp = int(rate["time"])
            rate_offset_seconds = self._broker_offset_for_epoch(
                raw_timestamp,
                offset_seconds,
            )
            normalized_timestamp = self._normalized_epoch(
                raw_timestamp,
                rate_offset_seconds,
            )
            result.append({
                "timestamp": normalized_timestamp,
                "sourceTimestamp": datetime.fromtimestamp(
                    normalized_timestamp,
                    timezone.utc,
                ).isoformat(),
                # Preserve the raw terminal clock alongside normalized UTC.
                "brokerTimestamp": datetime.fromtimestamp(
                    raw_timestamp,
                    timezone.utc,
                ).isoformat(),
                "brokerTimeOffsetSeconds": rate_offset_seconds,
                "brokerSymbol": broker_symbol,
                "open": float(rate["open"]),
                "high": float(rate["high"]),
                "low": float(rate["low"]),
                "close": float(rate["close"]),
                "tickVolume": int(rate["tick_volume"]),
                "realVolume": (
                    float(rate["real_volume"])
                    if "real_volume" in rate.dtype.names
                    else None
                ),
                "spread": int(rate["spread"]),
            })
        return result

    def _position_dict(self, position: Any) -> dict[str, Any]:
        offset_seconds = self._broker_time_offset_seconds(
            str(getattr(position, "symbol", "")),
        )
        raw_time = int(getattr(position, "time", 0))
        raw_time_msc = int(getattr(position, "time_msc", 0))
        latest_tick_time_msc = 0
        latest_tick_timestamp = None
        if mt5 is not None:
            try:
                latest_tick = mt5.symbol_info_tick(
                    str(getattr(position, "symbol", "")),
                )
                raw_tick_time_msc = int(
                    getattr(latest_tick, "time_msc", 0) or 0
                )
                if raw_tick_time_msc > 0:
                    tick_offset_seconds = self._broker_offset_for_epoch(
                        raw_tick_time_msc / 1000,
                        offset_seconds,
                    )
                    latest_tick_time_msc = (
                        raw_tick_time_msc - tick_offset_seconds * 1000
                    )
                    latest_tick_timestamp = datetime.fromtimestamp(
                        latest_tick_time_msc / 1000,
                        timezone.utc,
                    ).isoformat()
            except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
                # The caller treats a missing quote clock as low-quality
                # telemetry.  Position visibility itself must remain intact.
                pass
        gross_profit = float(getattr(position, "profit", 0.0) or 0.0)
        swap = float(getattr(position, "swap", 0.0) or 0.0)
        entry_commission = 0.0
        entry_fee = 0.0
        entry_cost_history_available = False
        position_identifier = int(
            getattr(position, "identifier", 0)
            or getattr(position, "ticket", 0)
            or 0
        )
        if mt5 is not None and position_identifier > 0:
            try:
                deals = list(
                    mt5.history_deals_get(position=position_identifier) or []
                )
                entry_types = {
                    int(getattr(mt5, "DEAL_ENTRY_IN", 0)),
                    int(getattr(mt5, "DEAL_ENTRY_INOUT", 2)),
                }
                entry_deals = [
                    deal
                    for deal in deals
                    if int(getattr(deal, "entry", -1)) in entry_types
                ]
                if entry_deals:
                    entry_commission = sum(
                        float(getattr(deal, "commission", 0.0) or 0.0)
                        for deal in entry_deals
                    )
                    entry_fee = sum(
                        float(getattr(deal, "fee", 0.0) or 0.0)
                        for deal in entry_deals
                    )
                    entry_cost_history_available = True
            except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
                # Positions must remain observable even while terminal history
                # is temporarily unavailable.  The completeness flag keeps
                # callers from mistaking the zero fallback for observed cost.
                pass
        incurred_entry_friction = entry_commission + entry_fee
        estimated_exit_commission = -abs(entry_commission)
        estimated_exit_fee = -abs(entry_fee)
        estimated_exit_friction = (
            estimated_exit_commission + estimated_exit_fee
        )
        estimated_net_liquidation_profit = (
            gross_profit
            + swap
            + incurred_entry_friction
            + estimated_exit_friction
        )
        return {
            "ticket": int(getattr(position, "ticket", 0)),
            "identifier": int(getattr(position, "identifier", 0)),
            "symbol": position.symbol,
            "volume": float(position.volume),
            "price_open": float(position.price_open),
            "price_current": float(position.price_current),
            "sl": float(position.sl),
            "tp": float(position.tp),
            "profit": gross_profit,
            "gross_position_profit": gross_profit,
            "swap": swap,
            "incurred_entry_commission": entry_commission,
            "incurred_entry_fee": entry_fee,
            "incurred_entry_friction": incurred_entry_friction,
            "estimated_exit_commission": estimated_exit_commission,
            "estimated_exit_fee": estimated_exit_fee,
            "estimated_symmetric_exit_friction": estimated_exit_friction,
            "estimated_net_liquidation_profit": (
                estimated_net_liquidation_profit
            ),
            # Stable public alias consumed by the exit manager.  Keep the
            # explicit estimated name above for audit/reporting.
            "net_liquidation_profit": estimated_net_liquidation_profit,
            "transaction_cost_estimate_complete": (
                entry_cost_history_available
            ),
            "transaction_cost_estimate_source": (
                "mt5_entry_deal_history_symmetric_exit"
                if entry_cost_history_available
                else "history_unavailable_zero_fallback"
            ),
            "magic": int(getattr(position, "magic", 0)),
            "type": int(getattr(position, "type", 0)),
            "comment": str(getattr(position, "comment", "")),
            "time": (
                self._normalized_epoch(raw_time, offset_seconds)
                if raw_time
                else 0
            ),
            "time_msc": (
                raw_time_msc - (offset_seconds * 1000)
                if raw_time_msc
                else 0
            ),
            "broker_time_offset_seconds": offset_seconds,
            "latest_tick_time_msc": latest_tick_time_msc,
            "latest_tick_timestamp": latest_tick_timestamp,
        }

    @_serialized_mt5_call
    def positions(self) -> list[dict[str, Any]]:
        ok, reason = self.connect()
        if not ok:
            return [{"available": False, "reason": reason}]
        return [self._position_dict(p) for p in mt5.positions_get() or []]

    @_serialized_mt5_call
    def position_outcome(self, position_ticket: int) -> dict[str, Any]:
        """Return current state or the realized outcome of one broker position.

        The worker uses this to reconcile positions closed directly by broker
        SL/TP before its candle-end exit pass reaches them.
        """
        ok, reason = self.connect()
        if not ok:
            return {"available": False, "reason": reason or "MT5_UNAVAILABLE"}
        positions = list(mt5.positions_get(ticket=position_ticket) or [])
        if positions:
            return {
                "available": True,
                "position_open": True,
                "position_ticket": position_ticket,
                "position": self._position_dict(positions[0]),
            }
        try:
            deals = list(mt5.history_deals_get(position=position_ticket) or [])
        except (TypeError, OSError):
            deals = []
        exit_types = {
            int(getattr(mt5, "DEAL_ENTRY_OUT", 1)),
            int(getattr(mt5, "DEAL_ENTRY_OUT_BY", 3)),
            int(getattr(mt5, "DEAL_ENTRY_INOUT", 2)),
        }
        exit_deals = [
            deal
            for deal in deals
            if int(getattr(deal, "entry", -1)) in exit_types
        ]
        broker_time_offset_seconds = 0
        if exit_deals:
            latest_exit_deal = _latest_deal(exit_deals)
            raw_exit_epoch = _deal_time_msc(latest_exit_deal) / 1_000
            broker_symbol = str(getattr(latest_exit_deal, "symbol", ""))
            current_offset = self._broker_time_offset_seconds(
                broker_symbol or None
            )
            broker_time_offset_seconds = self._broker_offset_for_epoch(
                raw_exit_epoch,
                current_offset,
            )
        outcome = _closed_position_outcome(
            deals,
            exit_types,
            broker_time_offset_seconds,
        )
        if outcome is None:
            return {
                "available": False,
                "position_open": False,
                "position_ticket": position_ticket,
                "reason": "POSITION_EXIT_HISTORY_NOT_READY",
            }
        return {
            "available": True,
            "position_open": False,
            "position_ticket": position_ticket,
            **outcome,
        }

    def _opening_tick_samples(
        self,
        broker_symbol: str,
        rate_times: set[int],
        opening_seconds: int,
    ) -> dict[int, dict[str, float]]:
        """Aggregate only the first few seconds of each M1 bar.

        Requests are chunked so a several-day bootstrap does not materialize
        the whole tick history in memory.  MT5 returns ``time_msc`` for the
        sub-second ordering needed by an opening observation.
        """
        if not rate_times:
            return {}
        first = min(rate_times)
        last = max(rate_times) + 60
        output: dict[int, dict[str, float]] = {}
        chunk_seconds = 6 * 60 * 60
        cursor = first
        while cursor < last:
            chunk_end = min(last, cursor + chunk_seconds)
            ticks = mt5.copy_ticks_range(
                broker_symbol,
                datetime.fromtimestamp(cursor, timezone.utc),
                datetime.fromtimestamp(chunk_end, timezone.utc),
                mt5.COPY_TICKS_INFO,
            )
            if ticks is not None:
                for tick in ticks:
                    time_msc = int(tick["time_msc"])
                    second = time_msc // 1000
                    minute = (second // 60) * 60
                    if minute not in rate_times:
                        continue
                    offset = time_msc - (minute * 1000)
                    if offset < 0 or offset > (opening_seconds * 1000):
                        continue
                    bid = float(tick["bid"])
                    ask = float(tick["ask"])
                    if bid <= 0 or ask <= 0 or ask < bid:
                        continue
                    mid = (bid + ask) / 2
                    spread = ask - bid
                    item = output.get(minute)
                    if item is None:
                        output[minute] = {
                            "first_mid": mid,
                            "last_mid": mid,
                            "high_mid": mid,
                            "low_mid": mid,
                            "mean_spread_price": spread,
                            "max_spread_price": spread,
                            "tick_count": 1,
                            "up_ticks": 0,
                            "down_ticks": 0,
                            "previous_mid": mid,
                        }
                        continue
                    previous = item["previous_mid"]
                    if mid > previous:
                        item["up_ticks"] += 1
                    elif mid < previous:
                        item["down_ticks"] += 1
                    item["previous_mid"] = mid
                    item["last_mid"] = mid
                    item["high_mid"] = max(item["high_mid"], mid)
                    item["low_mid"] = min(item["low_mid"], mid)
                    count = item["tick_count"] + 1
                    item["mean_spread_price"] = (
                        (item["mean_spread_price"] * item["tick_count"]) + spread
                    ) / count
                    item["max_spread_price"] = max(item["max_spread_price"], spread)
                    item["tick_count"] = count
            cursor = chunk_end
        for item in output.values():
            item.pop("previous_mid", None)
        return output

    @_serialized_mt5_call
    def fast_scalp_data(
        self,
        symbol: str,
        limit: int,
        opening_seconds: int,
        *,
        include_current: bool,
        include_history_opening: bool,
    ) -> list[dict[str, Any]]:
        ok, reason = self.connect()
        if not ok:
            raise RuntimeError(reason)
        info, broker_symbol = self._resolve_symbol(symbol)
        if info is None or broker_symbol is None:
            raise RuntimeError("SYMBOL_NOT_AVAILABLE")
        rates = mt5.copy_rates_from_pos(
            broker_symbol,
            mt5.TIMEFRAME_M1,
            0 if include_current else 1,
            limit,
        )
        if rates is None or len(rates) == 0:
            return []
        ordered = sorted(rates, key=lambda value: int(value["time"]))
        rate_times = {int(value["time"]) for value in ordered}
        current_tick = mt5.symbol_info_tick(broker_symbol)
        offset_seconds = self._broker_time_offset_seconds(
            broker_symbol,
            current_tick,
        )
        # MT5 rate/tick lookup remains in the broker's raw clock domain.  Only
        # values returned across the service boundary are normalized to UTC.
        broker_now = int(
            getattr(current_tick, "time", 0)
            or (time.time() + offset_seconds)
        )
        current_minute = (broker_now // 60) * 60
        requested_times = rate_times if include_history_opening else {
            value for value in rate_times if value == current_minute
        }
        opening = self._opening_tick_samples(
            broker_symbol,
            requested_times,
            opening_seconds,
        )
        result: list[dict[str, Any]] = []
        for rate in ordered:
            timestamp = int(rate["time"])
            rate_offset_seconds = self._broker_offset_for_epoch(
                timestamp,
                offset_seconds,
            )
            normalized_timestamp = self._normalized_epoch(
                timestamp,
                rate_offset_seconds,
            )
            sample = opening.get(timestamp)
            observation_ready = (
                timestamp != current_minute
                or broker_now >= timestamp + opening_seconds
            )
            opening_payload: dict[str, Any] = {
                "available": bool(sample) and observation_ready,
                "observationSeconds": opening_seconds,
                "firstMid": sample.get("first_mid") if sample else None,
                "lastMid": sample.get("last_mid") if sample else None,
                "highMid": sample.get("high_mid") if sample else None,
                "lowMid": sample.get("low_mid") if sample else None,
                "meanSpreadPrice": sample.get("mean_spread_price") if sample else None,
                "maxSpreadPrice": sample.get("max_spread_price") if sample else None,
                "tickCount": int(sample.get("tick_count", 0)) if sample else 0,
                "upTicks": int(sample.get("up_ticks", 0)) if sample else 0,
                "downTicks": int(sample.get("down_ticks", 0)) if sample else 0,
                "observedAt": datetime.fromtimestamp(
                    normalized_timestamp + opening_seconds,
                    timezone.utc,
                ).isoformat(),
            }
            result.append({
                "timestamp": normalized_timestamp,
                "candle": {
                    "open": float(rate["open"]),
                    "high": float(rate["high"]),
                    "low": float(rate["low"]),
                    "close": float(rate["close"]),
                    "tickVolume": int(rate["tick_volume"]),
                    "spread": int(rate["spread"]),
                },
                "opening": opening_payload,
            })
        return result

    @_serialized_mt5_call
    def risk_snapshot(self, strategy: str = "standard") -> dict[str, Any]:
        ok, reason = self.connect()
        if not ok:
            return {"available": False, "reason": reason}
        account = mt5.account_info()
        now = datetime.now(timezone.utc)
        day_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
        recent_start = now - timedelta(days=90)
        offset_seconds = self._broker_time_offset_seconds()
        day_start_offset = self._broker_offset_for_epoch(
            day_start.timestamp(),
            offset_seconds,
        )
        recent_start_offset = self._broker_offset_for_epoch(
            recent_start.timestamp(),
            offset_seconds,
        )
        now_offset = self._broker_offset_for_epoch(
            now.timestamp(),
            offset_seconds,
        )
        broker_now = now + timedelta(seconds=now_offset)
        today_deals = list(
            mt5.history_deals_get(
                day_start + timedelta(seconds=day_start_offset),
                broker_now,
            )
            or []
        )
        recent_deals = list(
            mt5.history_deals_get(
                recent_start + timedelta(seconds=recent_start_offset),
                broker_now,
            )
            or []
        )
        entry_in = {
            getattr(mt5, "DEAL_ENTRY_IN", 0),
            getattr(mt5, "DEAL_ENTRY_INOUT", 2),
        }
        entry_out = {
            getattr(mt5, "DEAL_ENTRY_OUT", 1),
            getattr(mt5, "DEAL_ENTRY_OUT_BY", 3),
            getattr(mt5, "DEAL_ENTRY_INOUT", 2),
        }
        raw_broker_day_deal_count = len(today_deals)
        raw_broker_trades_today = len({
            int(getattr(deal, "position_id", 0))
            for deal in today_deals
            if getattr(deal, "entry", None) in entry_in
            and int(getattr(deal, "position_id", 0)) > 0
        })
        raw_broker_realized_today = sum(
            _deal_net(deal)
            for deal in today_deals
            if getattr(deal, "entry", None) in entry_out
        )
        strategy_magic = self._magic_for_strategy(strategy)
        # Attribute a position to the strategy from its entry deal, not from
        # the magic copied onto a later close request.  This prevents a manual
        # or diagnostic position closed through the generic endpoint from
        # polluting strategy PnL/consecutive-loss counters.
        bot_position_ids = {
            int(getattr(deal, "position_id", 0))
            for deal in recent_deals
            if int(getattr(deal, "magic", 0)) == strategy_magic
            and getattr(deal, "entry", None) in entry_in
            and int(getattr(deal, "position_id", 0)) > 0
        }
        bot_today = [
            deal
            for deal in today_deals
            if int(getattr(deal, "position_id", 0)) in bot_position_ids
        ]
        raw_trades_today = len({
            int(getattr(deal, "position_id", 0))
            for deal in bot_today
            if getattr(deal, "entry", None) in entry_in
            and int(getattr(deal, "position_id", 0)) > 0
        })
        realized_today = sum(
            _deal_net(deal)
            for deal in bot_today
            if getattr(deal, "entry", None) in entry_out
        )
        open_positions = list(mt5.positions_get() or [])
        if strategy == "unified_candidate":
            strategy_positions = [
                position
                for position in open_positions
                if self._is_unified_candidate_position(position)
            ]
        elif strategy == "unified_learning_canary":
            strategy_positions = [
                position
                for position in open_positions
                if self._is_learning_canary_position(position)
            ]
        else:
            strategy_positions = [
                position
                for position in open_positions
                if int(getattr(position, "magic", 0)) == strategy_magic
            ]
        open_position_ids = {
            int(
                getattr(position, "identifier", 0)
                or getattr(position, "ticket", 0)
            )
            for position in strategy_positions
        }
        deals_by_position: dict[int, list[Any]] = {}
        for deal in recent_deals:
            position_id = int(getattr(deal, "position_id", 0))
            if position_id in bot_position_ids:
                deals_by_position.setdefault(position_id, []).append(deal)
        closed_position_outcomes: list[tuple[int, float]] = []
        for position_id, deals in deals_by_position.items():
            if position_id in open_position_ids:
                continue
            exits = [
                deal
                for deal in deals
                if getattr(deal, "entry", None) in entry_out
            ]
            if not exits:
                continue
            closed_position_outcomes.append((
                max(
                    int(
                        getattr(deal, "time_msc", 0)
                        or (int(getattr(deal, "time", 0)) * 1_000)
                    )
                    for deal in exits
                ),
                sum(_deal_net(deal) for deal in deals),
            ))
        closed_position_outcomes.sort(key=lambda item: item[0])
        raw_consecutive_losses = 0
        for _, net in reversed(closed_position_outcomes):
            if net >= 0:
                break
            raw_consecutive_losses += 1
        demo_mode = getattr(mt5, "ACCOUNT_TRADE_MODE_DEMO", None)
        actual_is_demo = (
            demo_mode is not None
            and getattr(account, "trade_mode", None) == demo_mode
        )
        candidate_session_eligible = (
            strategy == "unified_candidate"
            and getattr(self.settings, "trading_mode", "demo") == "demo"
            and not bool(
                getattr(self.settings, "live_trading_enabled", False)
            )
            and actual_is_demo
        )
        research_session = (
            self._candidate_research_epoch()
            if candidate_session_eligible
            else None
        )
        research_session_active = bool(
            research_session
            and research_session.get("action") == "demo_session_reset"
            and research_session.get("chainValid") is True
            and float(research_session.get("startedAtEpoch", 0.0))
                <= now.timestamp() + 5
        )
        session_started_at = (
            float(research_session["startedAtEpoch"])
            if research_session_active and research_session
            else None
        )

        def normalized_deal_epoch(deal: Any) -> float:
            raw_epoch = float(
                getattr(deal, "time_msc", 0)
                or (int(getattr(deal, "time", 0)) * 1_000)
            ) / 1_000
            deal_offset = self._broker_offset_for_epoch(
                raw_epoch,
                offset_seconds,
            )
            return float(self._normalized_epoch(raw_epoch, deal_offset))

        session_bot_today = (
            [
                deal
                for deal in bot_today
                if session_started_at is not None
                and normalized_deal_epoch(deal) >= session_started_at
            ]
            if research_session_active
            else bot_today
        )
        trades_today = len({
            int(getattr(deal, "position_id", 0))
            for deal in session_bot_today
            if getattr(deal, "entry", None) in entry_in
            and int(getattr(deal, "position_id", 0)) > 0
        })
        session_closed_position_outcomes = (
            [
                (closed_at_msc, net)
                for closed_at_msc, net in closed_position_outcomes
                if session_started_at is not None
                and (
                    self._normalized_epoch(
                        closed_at_msc / 1_000,
                        self._broker_offset_for_epoch(
                            closed_at_msc / 1_000,
                            offset_seconds,
                        ),
                    )
                    >= session_started_at
                )
            ]
            if research_session_active
            else closed_position_outcomes
        )
        consecutive_losses = 0
        for _, net in reversed(session_closed_position_outcomes):
            if net >= 0:
                break
            consecutive_losses += 1
        candidate_demo_cooldown_eligible = (
            strategy in {"unified_candidate", "unified_learning_canary"}
            and getattr(self.settings, "trading_mode", "demo") == "demo"
            and not bool(
                getattr(self.settings, "live_trading_enabled", False)
            )
            and actual_is_demo
        )
        cooldown_minutes = int(
            getattr(
                self.settings,
                "unified_learning_canary_loss_streak_cooldown_minutes"
                if strategy == "unified_learning_canary"
                else "unified_candidate_demo_loss_streak_cooldown_minutes",
                180 if strategy == "unified_learning_canary" else 360,
            )
        )
        cooldown_seconds = cooldown_minutes * 60
        effective_consecutive_losses = consecutive_losses
        cooldown_applied = False
        cooldown_age_seconds: float | None = None
        cooldown_remaining_seconds: float | None = None
        last_closed_loss_at: str | None = None
        if consecutive_losses > 0 and session_closed_position_outcomes:
            last_loss_time_msc, last_net = session_closed_position_outcomes[-1]
            if last_net < 0 and last_loss_time_msc > 0:
                raw_loss_epoch = last_loss_time_msc / 1_000
                loss_offset_seconds = self._broker_offset_for_epoch(
                    raw_loss_epoch,
                    offset_seconds,
                )
                normalized_loss_epoch = self._normalized_epoch(
                    raw_loss_epoch,
                    loss_offset_seconds,
                )
                last_closed_loss_at = datetime.fromtimestamp(
                    normalized_loss_epoch,
                    timezone.utc,
                ).isoformat()
                cooldown_age_seconds = max(
                    0.0,
                    now.timestamp() - normalized_loss_epoch,
                )
                cooldown_remaining_seconds = max(
                    0.0,
                    cooldown_seconds - cooldown_age_seconds,
                )
                cooldown_applied = bool(
                    candidate_demo_cooldown_eligible
                    and cooldown_age_seconds >= cooldown_seconds
                )
                if cooldown_applied:
                    effective_consecutive_losses = 0
        strategy_realized = sum(net for _, net in closed_position_outcomes)
        session_realized = sum(
            net for _, net in session_closed_position_outcomes
        )
        if strategy in {"unified_candidate", "unified_learning_canary"}:
            # Calculate the candidate drawdown from its own realized and open
            # PnL, not a different bot/manual position sharing this account.
            # Actual account equity is still returned and used for conservative
            # lot sizing; only activity/drawdown evidence is cohort-local.
            strategy_open_pnl = sum(
                float(getattr(position, "profit", 0.0))
                for position in strategy_positions
            )
            strategy_initial_equity = max(
                1e-9,
                float(account.balance) - strategy_realized,
            )
            strategy_current_equity = (
                strategy_initial_equity
                + strategy_realized
                + strategy_open_pnl
            )
            start_balance = max(
                1e-9,
                strategy_initial_equity + strategy_realized - realized_today,
            )
            raw_daily_drawdown = max(
                0.0,
                (start_balance - strategy_current_equity) / start_balance,
            )
            running_equity = strategy_initial_equity
            peak_equity = max(1e-9, running_equity)
            for _, net in closed_position_outcomes:
                running_equity += net
                peak_equity = max(peak_equity, running_equity)
            peak_equity = max(peak_equity, strategy_current_equity)
            raw_total_drawdown = max(
                0.0,
                (peak_equity - strategy_current_equity) / peak_equity,
            )
            # The epoch may restart only the Demo research quota and loss
            # streak.  It must never manufacture a fresh equity curve, so the
            # complete candidate-cohort daily drawdown remains a hard gate.
            daily_drawdown = raw_daily_drawdown
            total_drawdown = raw_total_drawdown
        else:
            strategy_open_pnl = 0.0
            start_balance = max(1e-9, float(account.balance) - realized_today)
            raw_daily_drawdown = max(
                0.0,
                (start_balance - float(account.equity)) / start_balance,
            )
            running_equity = float(account.balance) - strategy_realized
            peak_equity = max(1e-9, running_equity)
            for _, net in closed_position_outcomes:
                running_equity += net
                peak_equity = max(peak_equity, running_equity)
            strategy_current_equity = float(account.equity)
            peak_equity = max(peak_equity, strategy_current_equity)
            raw_total_drawdown = max(
                0.0,
                (peak_equity - strategy_current_equity) / peak_equity,
            )
            daily_drawdown = raw_daily_drawdown
            total_drawdown = raw_total_drawdown
        return {
            "available": True,
            "strategy": strategy,
            "strategyMagic": strategy_magic,
            "balance": float(account.balance),
            "equity": float(account.equity),
            "strategyEquity": strategy_current_equity,
            "strategyOpenPnl": strategy_open_pnl,
            "openPositions": len(strategy_positions),
            "accountOpenPositions": len(open_positions),
            "tradesToday": trades_today,
            "effectiveTradesToday": trades_today,
            "rawTradesToday": raw_trades_today,
            "rawBrokerDayDealCount": raw_broker_day_deal_count,
            "rawBrokerTradesToday": raw_broker_trades_today,
            "rawBrokerRealizedPnlToday": raw_broker_realized_today,
            "consecutiveLosses": consecutive_losses,
            "rawConsecutiveLosses": raw_consecutive_losses,
            "effectiveConsecutiveLosses": effective_consecutive_losses,
            "lastClosedLossAt": last_closed_loss_at,
            "lossStreakCooldownMinutes": cooldown_minutes,
            "lossStreakCooldownAgeSeconds": cooldown_age_seconds,
            "lossStreakCooldownRemainingSeconds": cooldown_remaining_seconds,
            "lossStreakCooldownEligible": candidate_demo_cooldown_eligible,
            "lossStreakCooldownApplied": cooldown_applied,
            "actualIsDemo": actual_is_demo,
            "realizedPnlToday": realized_today,
            "sessionRealizedPnl": (
                session_realized if research_session_active else None
            ),
            "dailyDrawdown": daily_drawdown,
            "rawDailyDrawdown": raw_daily_drawdown,
            "totalDrawdown": total_drawdown,
            "rawTotalDrawdown": raw_total_drawdown,
            "peakEquity90d": peak_equity,
            "researchSession": (
                {
                    "active": research_session_active,
                    "epochId": research_session.get("epochId"),
                    "startedAt": research_session.get("startedAt"),
                    "baselineEquity": research_session.get(
                        "baselineEquity"
                    ),
                    "auditHead": research_session.get("auditHead"),
                    "chainValid": research_session.get("chainValid"),
                    "effectiveQuotaAndStreakReset": True,
                    "rawBrokerHistoryPreserved": True,
                    "drawdownEvidencePreserved": True,
                    "dailyDrawdownReset": False,
                    "totalDrawdownReset": False,
                    "hardTotalDrawdownPreserved": True,
                }
                if research_session is not None
                else {"active": False}
            ),
            "margin": float(getattr(account, "margin", 0.0)),
            "marginFree": float(getattr(account, "margin_free", 0.0)),
            "marginLevel": float(getattr(account, "margin_level", 0.0)),
            "timestamp": now.isoformat(),
            "brokerTimeOffsetSeconds": now_offset,
        }

    @_serialized_mt5_call
    def plan_order(self, order: OrderPlanRequest) -> OrderPlanResponse:
        ok, reason = self.connect()
        if not ok:
            return OrderPlanResponse(
                accepted=False,
                blocked=True,
                block_reasons=[reason or "MT5_UNAVAILABLE"],
                signal_id=order.signal_id,
                symbol=order.symbol,
                direction=order.direction,
                model_version=order.model_version,
                model_status=order.model_status,
                confidence=order.confidence,
            )
        if order.strategy == "unified_learning_canary":
            account_reason = self._actual_demo_account_block_reason()
            if (
                self.settings.trading_mode != "demo"
                or self.settings.live_trading_enabled
                or account_reason is not None
            ):
                return OrderPlanResponse(
                    accepted=False,
                    blocked=True,
                    block_reasons=[
                        account_reason
                        or "UNIFIED_LEARNING_CANARY_DEMO_ACCOUNT_REQUIRED"
                    ],
                    signal_id=order.signal_id,
                    symbol=order.symbol,
                    direction=order.direction,
                    model_version=order.model_version,
                    model_status=order.model_status,
                    confidence=order.confidence,
                    strategy=order.strategy,
                )
        info, broker_symbol = self._resolve_symbol(order.symbol)
        tick = mt5.symbol_info_tick(broker_symbol) if broker_symbol else None
        if info is None or broker_symbol is None or tick is None:
            return OrderPlanResponse(
                accepted=False,
                blocked=True,
                block_reasons=["SYMBOL_TICK_UNAVAILABLE"],
                signal_id=order.signal_id,
                symbol=order.symbol,
                direction=order.direction,
                model_version=order.model_version,
                model_status=order.model_status,
                confidence=order.confidence,
            )
        # Capture the exact broker constraint from the same symbol-info
        # snapshot used to build this plan.  This is telemetry only: the
        # existing `min_stop` calculation below remains the sole execution
        # behavior and is intentionally unchanged.
        broker_metadata_observed_at = datetime.now(timezone.utc)
        broker_point = float(getattr(info, "point", 0.0))
        broker_stops_level = max(
            0,
            int(getattr(info, "trade_stops_level", 0)),
        )
        broker_minimum_distance_lineage = (
            {
                "contract_version": "broker-minimum-distance-lineage-v1",
                "broker_symbol": broker_symbol,
                "stops_level": broker_stops_level,
                "point": broker_point,
                "broker_minimum_distance_price": (
                    broker_stops_level * broker_point
                ),
                "observed_at": broker_metadata_observed_at,
                "metadata_version": "mt5-symbol-info-runtime-v1",
                "provenance": (
                    "MetaTrader5.symbol_info.trade_stops_level_x_point"
                ),
            }
            if math.isfinite(broker_point) and broker_point > 0
            else None
        )
        spread_points = (
            (tick.ask - tick.bid) / info.point if info.point else None
        )
        snapshot = self.risk_snapshot(order.strategy)
        reasons = common_execution_gate(
            order,
            self.settings,
            spread_points,
            snapshot if snapshot.get("available") else None,
        )
        reasons.extend(
            self._strategy_position_reasons(
                order.strategy,
                broker_symbol,
            )
        )
        if order.strategy == "fast_scalp" and not self.settings.fast_scalp_enabled:
            reasons.append("FAST_SCALP_DISABLED")
        order_type = (
            mt5.ORDER_TYPE_BUY
            if order.direction == "buy"
            else mt5.ORDER_TYPE_SELL
        )
        entry = float(tick.ask if order.direction == "buy" else tick.bid)
        min_stop = max(
            float(getattr(info, "trade_stops_level", 0)) * float(info.point),
            float(info.point),
        )
        stop_multiplier = (
            self.settings.unified_candidate_demo_stop_atr_multiplier
            if order.strategy in {"unified_candidate", "unified_learning_canary"}
            else self.settings.fast_scalp_demo_stop_atr_multiplier
            if order.strategy == "fast_scalp" and order.model_status == "rejected_exploration"
            else self.settings.fast_scalp_stop_atr_multiplier
            if order.strategy == "fast_scalp"
            else self.settings.rl_demo_stop_atr_multiplier
            if order.strategy == "rl_demo"
            else self.settings.stop_atr_multiplier
        )
        target_multiplier = (
            self.settings.unified_candidate_demo_target_atr_multiplier
            if order.strategy in {"unified_candidate", "unified_learning_canary"}
            else self.settings.fast_scalp_target_atr_multiplier
            if order.strategy == "fast_scalp"
            else self.settings.rl_demo_target_atr_multiplier
            if order.strategy == "rl_demo"
            else self.settings.target_atr_multiplier
        )
        unified_plan_contract = (
            order.strategy in {"unified_candidate", "unified_learning_canary"}
            and order.execution_plan_contract_version
            == "unified-cost-aware-order-plan-v1"
            and order.risk_distance is not None
            and order.target_distance is not None
            and math.isfinite(float(order.risk_distance))
            and math.isfinite(float(order.target_distance))
            and float(order.risk_distance) > 0
            and float(order.target_distance) > 0
        )
        planned_risk_distance = (
            float(order.risk_distance)
            if unified_plan_contract
            else 0.0
        )
        planned_target_distance = (
            float(order.target_distance)
            if unified_plan_contract
            else 0.0
        )
        stop_distance = max(
            order.atr * stop_multiplier,
            min_stop + abs(float(tick.ask) - float(tick.bid)),
            planned_risk_distance,
        )
        stop_loss = (
            entry - stop_distance
            if order.direction == "buy"
            else entry + stop_distance
        )
        digits = int(getattr(info, "digits", 5))
        stop_loss = round(stop_loss, digits)
        price_step = max(
            float(getattr(info, "trade_tick_size", 0.0)),
            float(info.point),
        )
        worst_entry = _worst_case_entry(
            order.direction,
            entry,
            float(info.point),
            self.settings.order_deviation_points,
        )
        worst_stop_distance = abs(worst_entry - stop_loss)
        # The target is built from the adverse fill, not the quote observed a
        # few network hops earlier.  This keeps R:R >= configured minimum even
        # when MT5 fills at the edge of the allowed deviation.
        minimum_target_distance = (
            abs(worst_entry - entry)
            + (self.settings.minimum_effective_risk_reward * worst_stop_distance)
        )
        target_distance = max(
            order.atr * target_multiplier,
            min_stop,
            minimum_target_distance,
            planned_target_distance,
        )
        raw_take_profit = (
            entry + target_distance
            if order.direction == "buy"
            else entry - target_distance
        )
        take_profit = _round_target_away_from_entry(
            order.direction,
            raw_take_profit,
            price_step,
            digits,
        )
        effective_risk_reward = _effective_risk_reward(
            order.direction,
            worst_entry,
            stop_loss,
            take_profit,
        )
        reasons.extend(
            _risk_reward_reasons(
                order.direction,
                worst_entry,
                stop_loss,
                take_profit,
                self.settings.minimum_effective_risk_reward,
            )
        )
        loss_per_lot = mt5.order_calc_profit(
            order_type,
            broker_symbol,
            1.0,
            worst_entry,
            stop_loss,
        )
        equity = float(snapshot.get("equity", 0.0))
        risk_budget = max(0.0, equity * self.settings.account_risk_per_trade)
        if loss_per_lot is None or abs(float(loss_per_lot)) <= 0:
            reasons.append("STOP_RISK_CALCULATION_FAILED")
            lot = 0.0
            estimated_stop_risk = None
        elif order.strategy == "unified_learning_canary":
            loss_per_lot = abs(float(loss_per_lot))
            # The research cohort always uses exactly the broker minimum. It
            # can never scale with confidence, equity, losses, or a router.
            lot = _normalize_volume(
                float(info.volume_min),
                float(info.volume_min),
                min(float(info.volume_max), self.settings.max_order_lot),
                float(info.volume_step),
            )
            estimated_stop_risk = loss_per_lot * lot if lot > 0 else None
            if lot <= 0 or not math.isclose(
                lot,
                float(info.volume_min),
                rel_tol=0,
                abs_tol=max(1e-12, float(info.volume_step) / 10),
            ):
                reasons.append("UNIFIED_LEARNING_CANARY_MINIMUM_LOT_UNAVAILABLE")
            if (
                estimated_stop_risk is None
                or risk_budget <= 0
                or estimated_stop_risk > risk_budget + max(0.01, risk_budget * 0.005)
            ):
                # Minimum-lot is a ceiling on *volume scaling*, not permission
                # to consume the independent daily loss budget in one order.
                reasons.append("MINIMUM_VOLUME_EXCEEDS_RISK_BUDGET")
        else:
            loss_per_lot = abs(float(loss_per_lot))
            raw_lot = risk_budget / loss_per_lot
            lot = _normalize_volume(
                min(raw_lot, self.settings.max_order_lot),
                float(info.volume_min),
                min(float(info.volume_max), self.settings.max_order_lot),
                float(info.volume_step),
            )
            estimated_stop_risk = loss_per_lot * lot if lot > 0 else None
            if lot <= 0:
                if self.settings.demo_unrestricted_active:
                    lot = _normalize_volume(
                        float(info.volume_min),
                        float(info.volume_min),
                        min(float(info.volume_max), self.settings.max_order_lot),
                        float(info.volume_step),
                    )
                    estimated_stop_risk = loss_per_lot * lot if lot > 0 else None
                if lot <= 0:
                    reasons.append("MINIMUM_VOLUME_EXCEEDS_RISK_BUDGET")
        reasons = list(dict.fromkeys(reasons))
        return OrderPlanResponse(
            accepted=not reasons,
            blocked=bool(reasons),
            block_reasons=reasons,
            signal_id=order.signal_id,
            symbol=order.symbol,
            broker_symbol=broker_symbol,
            direction=order.direction,
            lot=lot or None,
            entry_price=entry,
            stop_loss=stop_loss,
            take_profit=take_profit,
            spread_points=spread_points,
            risk_budget=risk_budget,
            estimated_stop_risk=estimated_stop_risk,
            effective_risk_reward=effective_risk_reward,
            execution_plan_contract_version=(
                order.execution_plan_contract_version
                if unified_plan_contract
                else None
            ),
            planned_risk_distance=(
                planned_risk_distance
                if unified_plan_contract
                else None
            ),
            planned_target_distance=(
                planned_target_distance
                if unified_plan_contract
                else None
            ),
            broker_minimum_distance_lineage=(
                broker_minimum_distance_lineage
            ),
            model_version=order.model_version,
            model_status=order.model_status,
            confidence=order.confidence,
            strategy=order.strategy,
        )

    def _filling_mode(self, info: Any) -> int:
        flags = int(getattr(info, "filling_mode", 0))
        symbol_ioc = int(getattr(mt5, "SYMBOL_FILLING_IOC", 2))
        symbol_fok = int(getattr(mt5, "SYMBOL_FILLING_FOK", 1))
        if flags & symbol_ioc:
            return mt5.ORDER_FILLING_IOC
        if flags & symbol_fok:
            return mt5.ORDER_FILLING_FOK
        return mt5.ORDER_FILLING_RETURN

    def _trade_request(
        self,
        order: OrderRequest,
        broker_symbol: str,
        info: Any,
        tick: Any,
    ) -> dict[str, Any]:
        is_buy = order.direction == "buy"
        return {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": broker_symbol,
            "volume": order.lot,
            "type": mt5.ORDER_TYPE_BUY if is_buy else mt5.ORDER_TYPE_SELL,
            "price": float(tick.ask if is_buy else tick.bid),
            "sl": order.stop_loss,
            "tp": order.take_profit,
            "deviation": self.settings.order_deviation_points,
            "magic": self._magic_for_strategy(order.strategy),
            "comment": _mt5_comment(order.comment),
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": self._filling_mode(info),
        }

    @_serialized_mt5_call
    def check_order(self, order: OrderRequest) -> OrderResponse:
        claims, authorization_reasons = self._authorization(order)
        if authorization_reasons or claims is None:
            return OrderResponse(
                accepted=False,
                blocked=True,
                block_reasons=authorization_reasons
                or ["SIGNED_RISK_AUTHORIZATION_REQUIRED"],
                execution_id=order.execution_id,
                reconciliation_status="not_started",
            )
        ok, reason = self.connect()
        if not ok:
            return OrderResponse(
                accepted=False,
                blocked=True,
                block_reasons=[reason or "MT5_UNAVAILABLE"],
                execution_id=order.execution_id,
            )
        info, broker_symbol = self._resolve_symbol(order.symbol)
        tick = mt5.symbol_info_tick(broker_symbol) if broker_symbol else None
        if info is None or broker_symbol is None or tick is None:
            return OrderResponse(
                accepted=False,
                blocked=True,
                block_reasons=["SYMBOL_TICK_UNAVAILABLE"],
                execution_id=order.execution_id,
            )
        spread = (tick.ask - tick.bid) / info.point if info.point else None
        snapshot = self.risk_snapshot(order.strategy)
        reasons = local_execution_gate(order, self.settings, spread, snapshot)
        if order.strategy == "unified_learning_canary" and not math.isclose(
            float(order.lot),
            float(info.volume_min),
            rel_tol=0,
            abs_tol=max(1e-12, float(info.volume_step) / 10),
        ):
            reasons.append("UNIFIED_LEARNING_CANARY_MINIMUM_LOT_REQUIRED")
        reasons.extend(
            self._strategy_position_reasons(
                order.strategy,
                broker_symbol,
            )
        )
        price = float(tick.ask if order.direction == "buy" else tick.bid)
        if order.direction == "buy" and (
            order.stop_loss >= price
            or (order.take_profit is not None and order.take_profit <= price)
        ):
            reasons.append("INVALID_BUY_SL_TP_GEOMETRY")
        if order.direction == "sell" and (
            order.stop_loss <= price
            or (order.take_profit is not None and order.take_profit >= price)
        ):
            reasons.append("INVALID_SELL_SL_TP_GEOMETRY")
        worst_entry = _worst_case_entry(
            order.direction,
            price,
            float(info.point),
            self.settings.order_deviation_points,
        )
        reasons.extend(
            _risk_reward_reasons(
                order.direction,
                worst_entry,
                order.stop_loss,
                order.take_profit,
                self.settings.minimum_effective_risk_reward,
            )
        )
        if reasons:
            return OrderResponse(
                accepted=False,
                blocked=True,
                block_reasons=list(dict.fromkeys(reasons)),
                execution_id=order.execution_id,
            )
        request = self._trade_request(order, broker_symbol, info, tick)
        checked = mt5.order_check(request)
        response = _namedtuple_dict(checked)
        accepted = bool(checked is not None and int(checked.retcode) == 0)
        rejected_reasons: list[str] = []
        if not accepted:
            retcode = int(getattr(checked, "retcode", -1)) if checked is not None else -1
            comment = str(getattr(checked, "comment", "unknown")).strip().upper()
            normalized_comment = "_".join(comment.split())[:60] or "UNKNOWN"
            rejected_reasons = [
                "MT5_ORDER_CHECK_REJECTED",
                f"MT5_RETCODE_{retcode}",
                f"MT5_COMMENT_{normalized_comment}",
            ]
            if checked is None:
                last_error = mt5.last_error()
                error_code = int(last_error[0]) if isinstance(last_error, tuple) and last_error else -1
                error_text = str(last_error[1]) if isinstance(last_error, tuple) and len(last_error) > 1 else str(last_error)
                normalized_error = "_".join(error_text.strip().upper().split())[:60] or "UNKNOWN"
                rejected_reasons.extend([f"MT5_LAST_ERROR_{error_code}", f"MT5_ERROR_{normalized_error}"])
        return OrderResponse(
            accepted=accepted,
            blocked=not accepted,
            block_reasons=[] if accepted else rejected_reasons,
            mt5_response=response,
            execution_id=order.execution_id,
            audit_lineage=authorization_lineage(
                claims,
                order.risk_authorization,
            ),
        )

    def _broker_execution_evidence(
        self,
        request: Mapping[str, Any],
        created_at: float,
        broker_result: Any | None = None,
    ) -> dict[str, Any] | None:
        """Read broker state back instead of trusting an `order_send` return."""
        _, broker_symbol = self._resolve_symbol(str(request["symbol"]))
        if broker_symbol is None:
            return None
        comment = _mt5_comment(str(request["executionComment"]))
        expected_direction = str(request["direction"])
        expected_volume = float(request["lot"])
        expected_position_type = (
            int(getattr(mt5, "POSITION_TYPE_BUY", 0))
            if expected_direction == "buy"
            else int(getattr(mt5, "POSITION_TYPE_SELL", 1))
        )
        result_order_ticket = _broker_result_ticket(broker_result, "order")
        strategy_magic = self._magic_for_strategy(
            str(request.get("strategy", "standard"))
        )
        candidates = [
            position
            for position in (mt5.positions_get(symbol=broker_symbol) or [])
            if int(getattr(position, "magic", 0)) == strategy_magic
            and (
                str(getattr(position, "comment", "")) == comment
                or (
                    result_order_ticket > 0
                    and int(getattr(position, "ticket", 0))
                    == result_order_ticket
                )
            )
            and int(getattr(position, "type", -1)) == expected_position_type
            and 0 < float(getattr(position, "volume", 0.0))
            <= expected_volume + 1e-9
        ]
        if candidates:
            position = max(
                candidates,
                key=lambda item: int(getattr(item, "time_msc", 0)),
            )
            return {
                "broker_state": "open_position",
                "position_ticket": int(getattr(position, "ticket", 0)),
                "position_snapshot": self._position_dict(position),
                "price": float(getattr(position, "price_open", 0.0)),
                "volume": float(getattr(position, "volume", 0.0)),
            }

        result_deal_ticket = _broker_result_ticket(broker_result, "deal")
        deals: list[Any] = []
        if result_deal_ticket > 0:
            try:
                deals = list(
                    mt5.history_deals_get(ticket=result_deal_ticket) or []
                )
            except (TypeError, OSError):
                deals = []
        if not deals:
            offset_seconds = self._broker_time_offset_seconds(broker_symbol)
            start = datetime.fromtimestamp(
                max(0.0, created_at - 120) + offset_seconds,
                timezone.utc,
            )
            end = datetime.now(timezone.utc) + timedelta(
                seconds=offset_seconds + 30,
            )
            try:
                deals = list(mt5.history_deals_get(start, end) or [])
            except (TypeError, OSError):
                deals = []
        entry_types = {
            int(getattr(mt5, "DEAL_ENTRY_IN", 0)),
            int(getattr(mt5, "DEAL_ENTRY_INOUT", 2)),
        }
        expected_deal_type = (
            int(getattr(mt5, "DEAL_TYPE_BUY", 0))
            if expected_direction == "buy"
            else int(getattr(mt5, "DEAL_TYPE_SELL", 1))
        )
        matching_deals = [
            deal
            for deal in deals
            if int(getattr(deal, "magic", 0)) == strategy_magic
            and str(getattr(deal, "symbol", "")) == broker_symbol
            and (
                str(getattr(deal, "comment", "")) == comment
                or (
                    result_deal_ticket > 0
                    and int(getattr(deal, "ticket", 0))
                    == result_deal_ticket
                )
            )
            and int(getattr(deal, "entry", -1)) in entry_types
            and int(getattr(deal, "type", -1)) == expected_deal_type
            and 0 < float(getattr(deal, "volume", 0.0))
            <= expected_volume + 1e-9
        ]
        if not matching_deals:
            return None
        deal = max(
            matching_deals,
            key=lambda item: int(getattr(item, "time_msc", 0)),
        )
        return {
            "broker_state": "entry_deal",
            "deal": int(getattr(deal, "ticket", 0)),
            "order": int(getattr(deal, "order", 0)),
            "position_ticket": int(getattr(deal, "position_id", 0)),
            "price": float(getattr(deal, "price", 0.0)),
            "volume": float(getattr(deal, "volume", 0.0)),
        }

    def _ledger_order_response(
        self,
        record: Mapping[str, Any],
        *,
        reconciliation_status: str,
    ) -> OrderResponse:
        status = str(record["status"])
        accepted = status == "FILLED"
        result = record.get("result")
        reasons = [] if accepted else (
            ["MT5_ORDER_REJECTED"]
            if status == "REJECTED"
            else ["EXECUTION_OUTCOME_UNCERTAIN_RECONCILIATION_REQUIRED"]
        )
        return OrderResponse(
            accepted=accepted,
            blocked=not accepted,
            block_reasons=reasons,
            mt5_response=dict(result) if isinstance(result, Mapping) else None,
            execution_id=str(record["execution_id"]),
            idempotent_replay=True,
            reconciliation_status=reconciliation_status,
            audit_lineage=self._ledger().audit_lineage(
                str(record["execution_id"]),
            ),
        )

    @_serialized_mt5_call
    def reconcile_execution(self, execution_id: str) -> OrderResponse:
        ledger = self._ledger()
        record = ledger.get(execution_id)
        if record is None:
            return OrderResponse(
                accepted=False,
                blocked=True,
                block_reasons=["EXECUTION_LEDGER_RECORD_NOT_FOUND"],
                execution_id=execution_id,
                reconciliation_status="rejected",
            )
        if record["status"] in _TERMINAL_EXECUTION_STATES:
            return self._ledger_order_response(
                record,
                reconciliation_status="recovered",
            )
        ok, reason = self.connect()
        if not ok:
            return OrderResponse(
                accepted=False,
                blocked=True,
                block_reasons=[
                    reason or "MT5_UNAVAILABLE",
                    "EXECUTION_RECONCILIATION_DEFERRED",
                ],
                execution_id=execution_id,
                reconciliation_status="uncertain",
                audit_lineage=ledger.audit_lineage(execution_id),
            )
        evidence = self._broker_execution_evidence(
            record["request"],
            float(record["created_at"]),
            record.get("result"),
        )
        if evidence is not None:
            ledger.finalize(
                execution_id,
                "FILLED",
                evidence,
                event_type="BROKER_EXECUTION_RECOVERED",
            )
            recovered = ledger.get(execution_id)
            assert recovered is not None
            return self._ledger_order_response(
                recovered,
                reconciliation_status="recovered",
            )
        ledger.finalize(
            execution_id,
            "UNCERTAIN",
            record.get("result") or {},
            event_type="BROKER_EXECUTION_NOT_YET_OBSERVED",
        )
        current = ledger.get(execution_id)
        assert current is not None
        return self._ledger_order_response(
            current,
            reconciliation_status="uncertain",
        )

    @_serialized_mt5_call
    def send_order(self, order: OrderRequest) -> OrderResponse:
        checked = self.check_order(order)
        if checked.blocked:
            log_event(
                self.logger,
                "order_blocked",
                signal_id=order.signal_id,
                reasons=checked.block_reasons,
            )
            return checked
        claims, authorization_reasons = self._authorization(order)
        if claims is None or authorization_reasons:
            return OrderResponse(
                accepted=False,
                blocked=True,
                block_reasons=authorization_reasons
                or ["SIGNED_RISK_AUTHORIZATION_REQUIRED"],
                execution_id=order.execution_id,
            )
        ledger = self._ledger()
        request_hash = order_request_fingerprint(order)
        lineage = authorization_lineage(claims, order.risk_authorization)
        reservation = ledger.reserve(order, request_hash, lineage)
        if reservation["state"] == "conflict":
            return OrderResponse(
                accepted=False,
                blocked=True,
                block_reasons=["EXECUTION_IDEMPOTENCY_CONFLICT"],
                execution_id=order.execution_id,
                idempotent_replay=True,
                reconciliation_status="rejected",
                audit_lineage=ledger.audit_lineage(order.execution_id),
            )
        if reservation["state"] == "terminal":
            record = ledger.get(order.execution_id)
            assert record is not None
            return self._ledger_order_response(
                record,
                reconciliation_status="recovered",
            )
        if reservation["state"] == "reconcile":
            return self.reconcile_execution(order.execution_id)

        info, broker_symbol = self._resolve_symbol(order.symbol)
        tick = mt5.symbol_info_tick(broker_symbol) if broker_symbol else None
        if info is None or broker_symbol is None or tick is None:
            response = {"reason": "SYMBOL_TICK_UNAVAILABLE"}
            ledger.finalize(
                order.execution_id,
                "REJECTED",
                response,
                event_type="PRE_SEND_REJECTED",
            )
            return OrderResponse(
                accepted=False,
                blocked=True,
                block_reasons=["SYMBOL_TICK_UNAVAILABLE"],
                mt5_response=response,
                execution_id=order.execution_id,
                reconciliation_status="rejected",
                audit_lineage=ledger.audit_lineage(order.execution_id),
            )
        spread = (tick.ask - tick.bid) / info.point if info.point else None
        snapshot = self.risk_snapshot(order.strategy)
        final_reasons = local_execution_gate(order, self.settings, spread, snapshot)
        if order.strategy == "unified_learning_canary" and not math.isclose(
            float(order.lot),
            float(info.volume_min),
            rel_tol=0,
            abs_tol=max(1e-12, float(info.volume_step) / 10),
        ):
            final_reasons.append(
                "UNIFIED_LEARNING_CANARY_MINIMUM_LOT_REQUIRED"
            )
        quoted_entry = float(tick.ask if order.direction == "buy" else tick.bid)
        worst_entry = _worst_case_entry(
            order.direction,
            quoted_entry,
            float(info.point),
            self.settings.order_deviation_points,
        )
        final_reasons.extend(
            _risk_reward_reasons(
                order.direction,
                worst_entry,
                order.stop_loss,
                order.take_profit,
                self.settings.minimum_effective_risk_reward,
            )
        )
        order_type = (
            mt5.ORDER_TYPE_BUY
            if order.direction == "buy"
            else mt5.ORDER_TYPE_SELL
        )
        try:
            final_stop_profit = mt5.order_calc_profit(
                order_type,
                broker_symbol,
                order.lot,
                worst_entry,
                order.stop_loss,
            )
        except (OSError, RuntimeError, TypeError, ValueError):
            final_stop_profit = None
        cash_risk_reasons, final_stop_risk, final_risk_budget = (
            _final_cash_risk_reasons(
                final_stop_profit,
                float(snapshot.get("equity", 0.0)),
                self.settings.account_risk_per_trade,
            )
        )
        final_reasons.extend(cash_risk_reasons)
        if final_reasons:
            response = {
                "quoted_entry_price": quoted_entry,
                "worst_case_entry_price": worst_entry,
                "effective_risk_reward": _effective_risk_reward(
                    order.direction,
                    worst_entry,
                    order.stop_loss,
                    order.take_profit,
                ),
                "final_stop_risk": final_stop_risk,
                "final_risk_budget": final_risk_budget,
            }
            ledger.finalize(
                order.execution_id,
                "REJECTED",
                response,
                event_type="FINAL_RISK_GATE_REJECTED",
            )
            return OrderResponse(
                accepted=False,
                blocked=True,
                block_reasons=list(dict.fromkeys(final_reasons)),
                mt5_response=response,
                execution_id=order.execution_id,
                reconciliation_status="rejected",
                audit_lineage=ledger.audit_lineage(order.execution_id),
            )
        request = self._trade_request(order, broker_symbol, info, tick)
        final_check = mt5.order_check(request)
        if final_check is None or int(getattr(final_check, "retcode", -1)) != 0:
            response = _namedtuple_dict(final_check)
            ledger.finalize(
                order.execution_id,
                "REJECTED",
                response,
                event_type="MT5_FINAL_CHECK_REJECTED",
            )
            return OrderResponse(
                accepted=False,
                blocked=True,
                block_reasons=["MT5_FINAL_ORDER_CHECK_REJECTED"],
                mt5_response=response,
                execution_id=order.execution_id,
                reconciliation_status="rejected",
                audit_lineage=ledger.audit_lineage(order.execution_id),
            )
        try:
            result = mt5.order_send(request)
        except (OSError, RuntimeError) as error:
            response = {"error": type(error).__name__}
            ledger.finalize(
                order.execution_id,
                "UNCERTAIN",
                response,
                event_type="MT5_SEND_EXCEPTION_OUTCOME_UNCERTAIN",
            )
            return OrderResponse(
                accepted=False,
                blocked=True,
                block_reasons=[
                    "MT5_SEND_FAILED",
                    "EXECUTION_OUTCOME_UNCERTAIN_RECONCILIATION_REQUIRED",
                ],
                mt5_response=response,
                execution_id=order.execution_id,
                reconciliation_status="uncertain",
                audit_lineage=ledger.audit_lineage(order.execution_id),
            )
        response = _namedtuple_dict(result) if result is not None else {
            "error": str(mt5.last_error())
        }
        # A partial fill leaves a real position open at the broker. Treating it
        # as a rejection finalizes the ledger terminally, so reconcile_execution
        # never revisits it and the position runs with no stop monitoring and no
        # exit manager. `close()` already accepts DONE_PARTIAL; submission must
        # too, and then let the evidence check confirm what actually filled.
        broker_reported_done = bool(
            result is not None
            and result.retcode in (
                mt5.TRADE_RETCODE_DONE,
                int(getattr(mt5, "TRADE_RETCODE_DONE_PARTIAL", 10010)),
            )
        )
        response["quoted_entry_price"] = quoted_entry
        response["worst_case_entry_price"] = worst_entry
        response["effective_risk_reward"] = _effective_risk_reward(
            order.direction,
            worst_entry,
            order.stop_loss,
            order.take_profit,
        )
        response["final_stop_risk"] = final_stop_risk
        response["final_risk_budget"] = final_risk_budget
        response["minimum_effective_risk_reward"] = (
            self.settings.minimum_effective_risk_reward
        )
        record = ledger.get(order.execution_id)
        assert record is not None
        evidence = (
            self._broker_execution_evidence(
                record["request"],
                float(record["created_at"]),
                result,
            )
            if broker_reported_done
            else None
        )
        if evidence is not None:
            response.update(evidence)
            ledger.finalize(
                order.execution_id,
                "FILLED",
                response,
                event_type="BROKER_EXECUTION_CONFIRMED",
            )
            accepted = True
            reconciliation_status = "confirmed"
            block_reasons: list[str] = []
        elif broker_reported_done:
            ledger.finalize(
                order.execution_id,
                "UNCERTAIN",
                response,
                event_type="BROKER_REPORTED_DONE_BUT_STATE_NOT_OBSERVED",
            )
            accepted = False
            reconciliation_status = "uncertain"
            block_reasons = [
                "EXECUTION_OUTCOME_UNCERTAIN_RECONCILIATION_REQUIRED"
            ]
        else:
            ledger.finalize(
                order.execution_id,
                "REJECTED",
                response,
                event_type="MT5_ORDER_REJECTED",
            )
            accepted = False
            reconciliation_status = "rejected"
            block_reasons = ["MT5_ORDER_REJECTED"]
        log_event(
            self.logger,
            "order_sent",
            signal_id=order.signal_id,
            accepted=accepted,
            symbol=order.symbol,
            broker_symbol=broker_symbol,
            execution_id=order.execution_id,
            reconciliation_status=reconciliation_status,
        )
        return OrderResponse(
            accepted=accepted,
            blocked=not accepted,
            block_reasons=block_reasons,
            mt5_response=response,
            execution_id=order.execution_id,
            reconciliation_status=reconciliation_status,
            audit_lineage=ledger.audit_lineage(order.execution_id),
        )

    def _smoke_config_reasons(self, symbol: str) -> list[str]:
        reasons: list[str] = []
        if not self.settings.demo_smoke_test_enabled:
            reasons.append("DEMO_SMOKE_TEST_DISABLED")
        if self.settings.trading_mode != "demo":
            reasons.append("DEMO_TRADING_MODE_REQUIRED")
        # This diagnostic must be impossible to invoke while the process is
        # configured to permit live execution, even if MT5 currently reports a
        # demo login.
        if self.settings.live_trading_enabled:
            reasons.append("LIVE_TRADING_MUST_BE_DISABLED")
        if symbol not in self.settings.allowed_symbols:
            reasons.append("SYMBOL_NOT_ALLOWED")
        if self.settings.demo_smoke_test_magic in {
            self.settings.mt5_magic,
            getattr(
                self.settings,
                "unified_candidate_mt5_magic",
                self.settings.mt5_magic,
            ),
            getattr(
                self.settings,
                "unified_learning_canary_mt5_magic",
                self.settings.mt5_magic,
            ),
        }:
            reasons.append("SMOKE_MAGIC_MUST_DIFFER_FROM_BOT_MAGIC")
        return reasons

    @staticmethod
    def _trading_state_reasons(terminal: Any, account: Any) -> list[str]:
        reasons: list[str] = []
        if terminal is None:
            reasons.append("MT5_TERMINAL_UNAVAILABLE")
        else:
            if not bool(getattr(terminal, "connected", False)):
                reasons.append("MT5_TERMINAL_DISCONNECTED")
            if not bool(getattr(terminal, "trade_allowed", False)):
                reasons.append("MT5_TERMINAL_TRADING_DISABLED")
            if bool(getattr(terminal, "tradeapi_disabled", False)):
                reasons.append("MT5_PYTHON_TRADING_DISABLED")
        if account is None:
            reasons.append("MT5_ACCOUNT_UNAVAILABLE")
        else:
            if not bool(getattr(account, "trade_allowed", False)):
                reasons.append("MT5_ACCOUNT_TRADING_DISABLED")
            if not bool(getattr(account, "trade_expert", False)):
                reasons.append("MT5_EXPERT_TRADING_DISABLED")
        return reasons

    def _smoke_preflight(
        self,
        symbol: str,
    ) -> tuple[list[str], Any | None, str | None]:
        reasons = self._smoke_config_reasons(symbol)
        if reasons:
            return reasons, None, None
        ok, reason = self.connect()
        if not ok:
            return [reason or "MT5_UNAVAILABLE"], None, None
        account = mt5.account_info()
        terminal = mt5.terminal_info()
        reasons.extend(self._trading_state_reasons(terminal, account))
        if account is not None and (
            getattr(account, "trade_mode", None)
            != mt5.ACCOUNT_TRADE_MODE_DEMO
        ):
            reasons.append("MT5_DEMO_ACCOUNT_REQUIRED")
        if account is not None and (
            getattr(account, "margin_mode", None)
            != getattr(mt5, "ACCOUNT_MARGIN_MODE_RETAIL_HEDGING", 2)
        ):
            # Netting could merge this diagnostic deal into an unrelated
            # position, making exact-ticket cleanup impossible.
            reasons.append("HEDGING_ACCOUNT_REQUIRED_FOR_SMOKE_TEST")
        if reasons:
            return list(dict.fromkeys(reasons)), None, None
        info, broker_symbol = self._resolve_symbol(symbol)
        if info is None or broker_symbol is None:
            return ["SYMBOL_NOT_AVAILABLE"], None, None
        trade_mode = int(getattr(info, "trade_mode", 0))
        if trade_mode in {
            int(getattr(mt5, "SYMBOL_TRADE_MODE_DISABLED", 0)),
            int(getattr(mt5, "SYMBOL_TRADE_MODE_CLOSEONLY", 3)),
        }:
            reasons.append("SYMBOL_NOT_OPEN_FOR_TRADING")
        minimum = float(getattr(info, "volume_min", 0.0))
        maximum = float(getattr(info, "volume_max", 0.0))
        if minimum <= 0 or maximum + 1e-12 < minimum:
            reasons.append("BROKER_VOLUME_RULES_INVALID")
        elif minimum > 0.01 + 1e-12:
            reasons.append("BROKER_MIN_VOLUME_EXCEEDS_SMOKE_CAP")
        point = float(getattr(info, "point", 0.0))
        if point <= 0:
            reasons.append("SYMBOL_POINT_INVALID")
        existing = [
            position
            for position in (mt5.positions_get() or [])
            if int(getattr(position, "magic", 0))
            == self.settings.demo_smoke_test_magic
        ]
        if existing:
            reasons.append("SMOKE_POSITION_ALREADY_OPEN")
        return list(dict.fromkeys(reasons)), info, broker_symbol

    @staticmethod
    def _smoke_direction(info: Any, cycle: int) -> str:
        trade_mode = int(getattr(info, "trade_mode", 0))
        if trade_mode == int(getattr(mt5, "SYMBOL_TRADE_MODE_LONGONLY", 1)):
            return "buy"
        if trade_mode == int(getattr(mt5, "SYMBOL_TRADE_MODE_SHORTONLY", 2)):
            return "sell"
        return "buy" if cycle % 2 == 1 else "sell"

    @staticmethod
    def _smoke_comment_matches(expected: str, actual: str) -> bool:
        """Accept an exact comment or a safe broker-side truncation.

        Some MT5 servers store fewer comment characters on the resulting
        position than they accepted in the order request.  The retained
        prefix must still be long enough to contain the diagnostic namespace
        and a useful portion of the random token.
        """
        return actual == expected or (
            len(actual) >= 8
            and len(actual) < len(expected)
            and expected.startswith(actual)
        )

    def _smoke_open_request(
        self,
        canonical_symbol: str,
        broker_symbol: str,
        info: Any,
        direction: str,
        comment: str,
    ) -> tuple[dict[str, Any] | None, float | None, str | None]:
        tick = mt5.symbol_info_tick(broker_symbol)
        if tick is None:
            return None, None, "SYMBOL_TICK_UNAVAILABLE"
        point = float(getattr(info, "point", 0.0))
        if point <= 0:
            return None, None, "SYMBOL_POINT_INVALID"
        bid = float(getattr(tick, "bid", 0.0))
        ask = float(getattr(tick, "ask", 0.0))
        if (
            not math.isfinite(bid)
            or not math.isfinite(ask)
            or bid <= 0
            or ask <= 0
        ):
            return None, None, "SYMBOL_PRICE_INVALID"
        spread_points = (ask - bid) / point
        if not math.isfinite(spread_points) or spread_points < 0:
            return None, None, "SPREAD_INVALID"
        if spread_points > self.settings.max_spread_for(
                canonical_symbol,
                "fast_scalp",
        ):
            return None, spread_points, "SPREAD_TOO_WIDE"
        minimum = float(getattr(info, "volume_min", 0.0))
        if minimum <= 0 or minimum > 0.01 + 1e-12:
            return None, spread_points, "BROKER_MIN_VOLUME_EXCEEDS_SMOKE_CAP"
        is_buy = direction == "buy"
        price = ask if is_buy else bid
        stop_level = max(
            int(getattr(info, "trade_stops_level", 0)),
            int(getattr(info, "trade_freeze_level", 0)),
            1,
        )
        distance_points = max(
            stop_level + 2,
            int(math.ceil(spread_points * 4)),
            50,
        )
        distance = distance_points * point
        digits = int(getattr(info, "digits", 5))
        stop_loss = round(price - distance if is_buy else price + distance, digits)
        take_profit = round(price + distance if is_buy else price - distance, digits)
        if (
            stop_loss <= 0
            or take_profit <= 0
            or (is_buy and not (stop_loss < price < take_profit))
            or (not is_buy and not (take_profit < price < stop_loss))
        ):
            return None, spread_points, "INVALID_SMOKE_SL_TP_GEOMETRY"
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": broker_symbol,
            "volume": minimum,
            "type": mt5.ORDER_TYPE_BUY if is_buy else mt5.ORDER_TYPE_SELL,
            "price": price,
            "sl": stop_loss,
            "tp": take_profit,
            "deviation": self.settings.order_deviation_points,
            "magic": self.settings.demo_smoke_test_magic,
            "comment": comment,
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": self._filling_mode(info),
        }
        return request, spread_points, None

    def _find_smoke_position(
        self,
        broker_symbol: str,
        comment: str,
        wait_seconds: float = 2.0,
    ) -> tuple[Any | None, str | None]:
        deadline = time.monotonic() + wait_seconds
        while True:
            matches = [
                position
                for position in (mt5.positions_get(symbol=broker_symbol) or [])
                if int(getattr(position, "magic", 0))
                == self.settings.demo_smoke_test_magic
                and self._smoke_comment_matches(
                    comment,
                    str(getattr(position, "comment", "")),
                )
            ]
            if len(matches) > 1:
                return None, "MULTIPLE_SMOKE_POSITIONS_MATCHED"
            if len(matches) == 1:
                ticket = int(getattr(matches[0], "ticket", 0))
                exact = list(mt5.positions_get(ticket=ticket) or [])
                if (
                    ticket > 0
                    and len(exact) == 1
                    and int(getattr(exact[0], "ticket", 0)) == ticket
                    and str(getattr(exact[0], "symbol", "")) == broker_symbol
                    and int(getattr(exact[0], "magic", 0))
                    == self.settings.demo_smoke_test_magic
                    and self._smoke_comment_matches(
                        comment,
                        str(getattr(exact[0], "comment", "")),
                    )
                ):
                    return exact[0], None
                return None, "SMOKE_POSITION_EXACT_VERIFICATION_FAILED"
            if time.monotonic() >= deadline:
                return None, "SMOKE_POSITION_NOT_FOUND"
            time.sleep(0.1)

    def _smoke_has_exit_deal(self, position_ticket: int) -> bool:
        try:
            deals = list(mt5.history_deals_get(position=position_ticket) or [])
        except (TypeError, OSError):
            return False
        exit_types = {
            int(getattr(mt5, "DEAL_ENTRY_OUT", 1)),
            int(getattr(mt5, "DEAL_ENTRY_OUT_BY", 3)),
            int(getattr(mt5, "DEAL_ENTRY_INOUT", 2)),
        }
        return any(
            int(getattr(deal, "magic", 0))
            == self.settings.demo_smoke_test_magic
            and int(getattr(deal, "entry", -1)) in exit_types
            for deal in deals
        )

    def _close_smoke_position(
        self,
        position_ticket: int,
        broker_symbol: str,
        comment: str,
    ) -> tuple[bool, str | None]:
        positions = list(mt5.positions_get(ticket=position_ticket) or [])
        if not positions:
            if self._smoke_has_exit_deal(position_ticket):
                return True, None
            return False, "SMOKE_POSITION_DISAPPEARED_WITHOUT_EXIT_DEAL"
        if len(positions) != 1:
            return False, "SMOKE_POSITION_TICKET_NOT_UNIQUE"
        position = positions[0]
        if (
            int(getattr(position, "ticket", 0)) != position_ticket
            or str(getattr(position, "symbol", "")) != broker_symbol
            or int(getattr(position, "magic", 0))
            != self.settings.demo_smoke_test_magic
            or not self._smoke_comment_matches(
                comment,
                str(getattr(position, "comment", "")),
            )
        ):
            return False, "SMOKE_CLOSE_IDENTITY_MISMATCH"
        trading_reasons = self._trading_state_reasons(
            mt5.terminal_info(),
            mt5.account_info(),
        )
        if trading_reasons:
            return False, trading_reasons[0]
        tick = mt5.symbol_info_tick(broker_symbol)
        info = mt5.symbol_info(broker_symbol)
        if tick is None or info is None:
            return False, "SYMBOL_TICK_UNAVAILABLE"
        is_buy = int(getattr(position, "type", -1)) == mt5.POSITION_TYPE_BUY
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "position": position_ticket,
            "symbol": broker_symbol,
            "volume": float(getattr(position, "volume", 0.0)),
            "type": mt5.ORDER_TYPE_SELL if is_buy else mt5.ORDER_TYPE_BUY,
            "price": float(tick.bid if is_buy else tick.ask),
            "deviation": self.settings.order_deviation_points,
            "magic": self.settings.demo_smoke_test_magic,
            "comment": comment,
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": self._filling_mode(info),
        }
        checked = mt5.order_check(request)
        if checked is None or int(getattr(checked, "retcode", -1)) != 0:
            return False, "MT5_SMOKE_CLOSE_CHECK_REJECTED"
        result = mt5.order_send(request)
        if (
            result is None
            or int(getattr(result, "retcode", -1))
            != int(mt5.TRADE_RETCODE_DONE)
        ):
            return False, "MT5_SMOKE_CLOSE_REJECTED"
        deadline = time.monotonic() + 2.0
        while mt5.positions_get(ticket=position_ticket):
            if time.monotonic() >= deadline:
                return False, "SMOKE_POSITION_STILL_OPEN_AFTER_CLOSE"
            time.sleep(0.1)
        return True, None

    def _smoke_realized_pnl(self, position_ticket: int) -> float | None:
        try:
            deals = list(mt5.history_deals_get(position=position_ticket) or [])
        except (TypeError, OSError):
            return None
        matching = [
            deal
            for deal in deals
            if int(getattr(deal, "magic", 0))
            == self.settings.demo_smoke_test_magic
        ]
        if not matching:
            return None
        return sum(_deal_net(deal) for deal in matching)

    @_serialized_mt5_call
    def demo_smoke_test(
        self,
        request: DemoSmokeTestRequest,
    ) -> DemoSmokeTestResponse:
        base = {
            "symbol": request.symbol,
            "requested_count": request.count,
            "completed_count": 0,
            "hold_seconds": request.hold_seconds,
            "stopped_early": True,
            "smoke_magic": self.settings.demo_smoke_test_magic,
            "total_realized_pnl": 0.0,
            "cycles": [],
        }
        if not self._smoke_lock.acquire(blocking=False):
            return DemoSmokeTestResponse(
                success=False,
                blocked=True,
                block_reasons=["DEMO_SMOKE_TEST_ALREADY_RUNNING"],
                **base,
            )
        try:
            reasons, info, broker_symbol = self._smoke_preflight(request.symbol)
            if reasons or info is None or broker_symbol is None:
                return DemoSmokeTestResponse(
                    success=False,
                    blocked=True,
                    block_reasons=reasons or ["SMOKE_PREFLIGHT_FAILED"],
                    broker_symbol=broker_symbol,
                    **base,
                )
            cycles: list[DemoSmokeCycle] = []
            completed = 0
            total_pnl = 0.0
            for cycle_number in range(1, request.count + 1):
                direction = self._smoke_direction(info, cycle_number)
                # Keep this below conservative broker comment limits.  Some
                # MT5 servers silently truncate longer position comments.
                comment = f"fsmk{uuid4().hex[:8]}{cycle_number}"
                lot = float(getattr(info, "volume_min", 0.0))
                position_ticket: int | None = None
                opened = False
                open_attempted = False
                cleanup_required = False
                verified = False
                closed = False
                spread_points: float | None = None
                failure: str | None = None
                try:
                    cycle_reasons, cycle_info, cycle_broker = self._smoke_preflight(
                        request.symbol,
                    )
                    if cycle_reasons or cycle_info is None or cycle_broker is None:
                        raise _SmokeTestFailure(
                            (cycle_reasons or ["SMOKE_PREFLIGHT_FAILED"])[0]
                        )
                    info, broker_symbol = cycle_info, cycle_broker
                    order, spread_points, order_reason = self._smoke_open_request(
                        request.symbol,
                        broker_symbol,
                        info,
                        direction,
                        comment,
                    )
                    if order is None:
                        raise _SmokeTestFailure(
                            order_reason or "SMOKE_ORDER_BUILD_FAILED"
                        )
                    checked = mt5.order_check(order)
                    if checked is None or int(getattr(checked, "retcode", -1)) != 0:
                        raise _SmokeTestFailure("MT5_SMOKE_OPEN_CHECK_REJECTED")
                    open_attempted = True
                    cleanup_required = True
                    result = mt5.order_send(order)
                    if (
                        result is None
                        or int(getattr(result, "retcode", -1))
                        != int(mt5.TRADE_RETCODE_DONE)
                    ):
                        # A documented partial fill can have created a
                        # position. Other explicit rejection codes mean no
                        # cleanup is expected; ``None`` remains uncertain.
                        if result is not None and int(
                            getattr(result, "retcode", -1)
                        ) != int(getattr(mt5, "TRADE_RETCODE_DONE_PARTIAL", 10010)):
                            cleanup_required = False
                        raise _SmokeTestFailure("MT5_SMOKE_OPEN_REJECTED")
                    opened = True
                    position, position_reason = self._find_smoke_position(
                        broker_symbol,
                        comment,
                    )
                    if position is None:
                        raise _SmokeTestFailure(
                            position_reason or "SMOKE_POSITION_NOT_FOUND"
                        )
                    position_ticket = int(position.ticket)
                    verified = True
                    time.sleep(request.hold_seconds)
                except _SmokeTestFailure as error:
                    failure = str(error)
                except Exception as error:  # keep operational details in logs
                    failure = "SMOKE_INTERNAL_ERROR"
                    log_event(
                        self.logger,
                        "demo_smoke_test_exception",
                        cycle=cycle_number,
                        error=str(error),
                    )
                finally:
                    # If MT5 accepted the request but ticket resolution failed,
                    # make one exact magic+comment recovery attempt before
                    # leaving the cycle.  Never close by symbol alone.
                    if position_ticket is None and open_attempted:
                        recovered, _ = self._find_smoke_position(
                            broker_symbol,
                            comment,
                            wait_seconds=0.5,
                        )
                        if recovered is not None:
                            position_ticket = int(recovered.ticket)
                            opened = True
                    if position_ticket is not None:
                        closed, close_reason = self._close_smoke_position(
                            position_ticket,
                            broker_symbol,
                            comment,
                        )
                        if not closed and failure is None:
                            failure = close_reason or "SMOKE_CLOSE_FAILED"
                        elif not closed and close_reason:
                            failure = f"{failure};{close_reason}"
                    elif cleanup_required:
                        failure = (
                            f"{failure};SMOKE_CLEANUP_TICKET_UNRESOLVED"
                            if failure
                            else "SMOKE_CLEANUP_TICKET_UNRESOLVED"
                        )
                realized_pnl = (
                    self._smoke_realized_pnl(position_ticket)
                    if position_ticket is not None and closed
                    else None
                )
                if realized_pnl is not None:
                    total_pnl += realized_pnl
                cycle_ok = opened and verified and closed and failure is None
                cycles.append(
                    DemoSmokeCycle(
                        cycle=cycle_number,
                        status="completed" if cycle_ok else "failed",
                        direction=direction,
                        comment=comment,
                        position_ticket=position_ticket,
                        lot=lot,
                        spread_points=spread_points,
                        opened=opened,
                        verified=verified,
                        closed=closed,
                        realized_pnl=realized_pnl,
                        error=failure,
                    )
                )
                log_event(
                    self.logger,
                    "demo_smoke_test_cycle",
                    cycle=cycle_number,
                    status="completed" if cycle_ok else "failed",
                    symbol=request.symbol,
                    broker_symbol=broker_symbol,
                    position_ticket=position_ticket,
                    realized_pnl=realized_pnl,
                    error=failure,
                )
                if not cycle_ok:
                    break
                completed += 1
            success = completed == request.count
            return DemoSmokeTestResponse(
                success=success,
                blocked=False,
                block_reasons=[],
                symbol=request.symbol,
                broker_symbol=broker_symbol,
                requested_count=request.count,
                completed_count=completed,
                hold_seconds=request.hold_seconds,
                stopped_early=not success,
                smoke_magic=self.settings.demo_smoke_test_magic,
                total_realized_pnl=total_pnl,
                cycles=cycles,
            )
        finally:
            self._smoke_lock.release()

    @_serialized_mt5_call
    def protect_position(
        self,
        protection: PositionProtectionRequest,
    ) -> OrderResponse:
        """Tighten a managed Demo position's SL on the broker.

        This endpoint is intentionally monotonic: it may move a stop toward
        profit, but it can never widen risk.  The broker-side SL remains active
        if the worker or terminal integration later restarts.
        """
        ok, reason = self.connect()
        if not ok:
            return OrderResponse(
                accepted=False,
                blocked=True,
                block_reasons=[reason or "MT5_UNAVAILABLE"],
            )
        if not bool(getattr(self.settings, "auto_trade_enabled", False)):
            return OrderResponse(
                accepted=False,
                blocked=True,
                block_reasons=["AUTO_TRADE_DISABLED"],
            )
        if (
            str(getattr(self.settings, "trading_mode", "demo")).lower()
            != "demo"
            or bool(getattr(self.settings, "live_trading_enabled", False))
        ):
            return OrderResponse(
                accepted=False,
                blocked=True,
                block_reasons=["PROFIT_PROTECTION_DEMO_ONLY"],
            )
        account_reason = self._actual_demo_account_block_reason()
        if account_reason is not None:
            return OrderResponse(
                accepted=False,
                blocked=True,
                block_reasons=[account_reason],
            )
        positions = list(
            mt5.positions_get(ticket=protection.position_ticket) or []
        )
        if len(positions) != 1:
            return OrderResponse(
                accepted=False,
                blocked=True,
                block_reasons=(
                    ["POSITION_NOT_FOUND"]
                    if not positions
                    else ["POSITION_TICKET_NOT_UNIQUE"]
                ),
            )
        position = positions[0]
        comment = str(getattr(position, "comment", "")).lower()
        position_magic = int(getattr(position, "magic", 0))
        owned = (
            self._is_unified_candidate_position(position)
            if protection.strategy == "unified_candidate"
            else self._is_learning_canary_position(position)
            if protection.strategy == "unified_learning_canary"
            else position_magic == self._magic_for_strategy(
                protection.strategy,
            )
            and (
                comment.startswith("fs-")
                or comment.startswith("fast-scalp")
                if protection.strategy == "fast_scalp"
                else comment.startswith("rl-")
                or comment.startswith("rl-demo")
            )
        )
        if not owned:
            return OrderResponse(
                accepted=False,
                blocked=True,
                block_reasons=["POSITION_NOT_OWNED_BY_STRATEGY"],
            )
        info = mt5.symbol_info(position.symbol)
        tick = mt5.symbol_info_tick(position.symbol)
        if info is None or tick is None:
            return OrderResponse(
                accepted=False,
                blocked=True,
                block_reasons=["SYMBOL_TICK_UNAVAILABLE"],
            )
        is_buy = position.type == mt5.POSITION_TYPE_BUY
        point = max(float(getattr(info, "point", 0.0)), 1e-12)
        price_step = max(
            float(getattr(info, "trade_tick_size", 0.0)),
            point,
        )
        digits = int(getattr(info, "digits", 5))
        minimum_distance = (
            max(
                float(getattr(info, "trade_stops_level", 0)),
                float(getattr(info, "trade_freeze_level", 0)),
                1.0,
            )
            * point
        )
        requested_stop = float(protection.stop_loss)
        if is_buy:
            maximum_allowed = float(tick.bid) - minimum_distance
            raw_applied = min(requested_stop, maximum_allowed)
            applied_units = math.floor(
                (raw_applied / price_step) + 1e-12,
            )
        else:
            minimum_allowed = float(tick.ask) + minimum_distance
            raw_applied = max(requested_stop, minimum_allowed)
            applied_units = math.ceil(
                (raw_applied / price_step) - 1e-12,
            )
        applied_stop = round(applied_units * price_step, digits)
        previous_stop = float(getattr(position, "sl", 0.0) or 0.0)
        improvement = (
            applied_stop - previous_stop
            if is_buy
            else previous_stop - applied_stop
        )
        if applied_stop <= 0:
            return OrderResponse(
                accepted=False,
                blocked=True,
                block_reasons=["PROTECTIVE_STOP_INVALID"],
            )
        if previous_stop > 0 and improvement < price_step - 1e-12:
            return OrderResponse(
                accepted=True,
                blocked=False,
                block_reasons=[],
                mt5_response={
                    "position_ticket": int(position.ticket),
                    "requested_stop_loss": requested_stop,
                    "previous_stop_loss": previous_stop,
                    "applied_stop_loss": previous_stop,
                    "modified": False,
                    "idempotent": True,
                    "server_side": True,
                    "policy_version": protection.policy_version,
                    "reason": protection.reason,
                },
            )
        request = {
            "action": mt5.TRADE_ACTION_SLTP,
            "position": int(position.ticket),
            "symbol": position.symbol,
            "sl": applied_stop,
            "tp": float(getattr(position, "tp", 0.0) or 0.0),
        }
        checked = mt5.order_check(request)
        if checked is None or int(checked.retcode) != 0:
            return OrderResponse(
                accepted=False,
                blocked=True,
                block_reasons=["MT5_PROTECTION_CHECK_REJECTED"],
                mt5_response={
                    **_namedtuple_dict(checked),
                    "request": request,
                    "requested_stop_loss": requested_stop,
                    "previous_stop_loss": previous_stop,
                },
            )
        broker_result = mt5.order_send(request)
        result_code = int(getattr(broker_result, "retcode", -1))
        accepted_codes = {
            int(mt5.TRADE_RETCODE_DONE),
            int(getattr(mt5, "TRADE_RETCODE_NO_CHANGES", 10025)),
        }
        accepted = broker_result is not None and result_code in accepted_codes
        response = _namedtuple_dict(broker_result)
        response.update(
            {
                "request": request,
                "position_ticket": int(position.ticket),
                "requested_stop_loss": requested_stop,
                "previous_stop_loss": previous_stop,
                "applied_stop_loss": applied_stop,
                "modified": accepted
                and result_code != int(
                    getattr(mt5, "TRADE_RETCODE_NO_CHANGES", 10025),
                ),
                "server_side": True,
                "policy_version": protection.policy_version,
                "reason": protection.reason,
            }
        )
        return OrderResponse(
            accepted=accepted,
            blocked=not accepted,
            block_reasons=(
                [] if accepted else ["MT5_PROTECTIVE_STOP_REJECTED"]
            ),
            mt5_response=response,
        )

    @_serialized_mt5_call
    def close(self, position_ticket: int) -> OrderResponse:
        ok, reason = self.connect()
        if not ok:
            return OrderResponse(
                accepted=False,
                blocked=True,
                block_reasons=[reason or "MT5_UNAVAILABLE"],
            )
        if not self.settings.auto_trade_enabled:
            return OrderResponse(
                accepted=False,
                blocked=True,
                block_reasons=["AUTO_TRADE_DISABLED"],
            )
        if (
            str(getattr(self.settings, "trading_mode", "demo")).lower()
            != "demo"
            or bool(getattr(self.settings, "live_trading_enabled", False))
        ):
            return OrderResponse(
                accepted=False,
                blocked=True,
                block_reasons=["POSITION_CLOSE_DEMO_ONLY"],
            )
        account_reason = self._actual_demo_account_block_reason()
        if account_reason is not None:
            return OrderResponse(
                accepted=False,
                blocked=True,
                block_reasons=[account_reason],
            )
        positions = mt5.positions_get(ticket=position_ticket)
        if not positions:
            return OrderResponse(
                accepted=False,
                blocked=True,
                block_reasons=["POSITION_NOT_FOUND"],
            )
        position = positions[0]
        tick = mt5.symbol_info_tick(position.symbol)
        info = mt5.symbol_info(position.symbol)
        if tick is None or info is None:
            return OrderResponse(
                accepted=False,
                blocked=True,
                block_reasons=["SYMBOL_TICK_UNAVAILABLE"],
            )
        is_buy = position.type == mt5.POSITION_TYPE_BUY
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "position": position.ticket,
            "symbol": position.symbol,
            "volume": position.volume,
            "type": mt5.ORDER_TYPE_SELL if is_buy else mt5.ORDER_TYPE_BUY,
            "price": tick.bid if is_buy else tick.ask,
            "deviation": self.settings.order_deviation_points,
            # Preserve the position's own magic on exit.  In particular this
            # keeps Unified Candidate Demo closes inside their isolated
            # observation cohort instead of writing a legacy bot magic.
            "magic": int(getattr(position, "magic", self.settings.mt5_magic)),
            "comment": "forex-ai-trader close",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": self._filling_mode(info),
        }
        checked = mt5.order_check(request)
        if checked is None or int(checked.retcode) != 0:
            return OrderResponse(
                accepted=False,
                blocked=True,
                block_reasons=["MT5_CLOSE_CHECK_REJECTED"],
                mt5_response=_namedtuple_dict(checked),
            )
        result = mt5.order_send(request)
        accepted = bool(
            result is not None and result.retcode == mt5.TRADE_RETCODE_DONE
        )
        response = _namedtuple_dict(result) if result is not None else {
            "error": str(mt5.last_error())
        }
        response["position_snapshot_before"] = self._position_dict(position)
        if accepted:
            try:
                deals = list(
                    mt5.history_deals_get(position=position_ticket) or []
                )
            except (AttributeError, TypeError, OSError, RuntimeError):
                deals = []
            exit_types = {
                int(getattr(mt5, "DEAL_ENTRY_OUT", 1)),
                int(getattr(mt5, "DEAL_ENTRY_OUT_BY", 3)),
                int(getattr(mt5, "DEAL_ENTRY_INOUT", 2)),
            }
            exit_deals = [
                deal
                for deal in deals
                if int(getattr(deal, "entry", -1)) in exit_types
            ]
            outcome = None
            if exit_deals:
                latest_exit_deal = _latest_deal(exit_deals)
                raw_exit_epoch = _deal_time_msc(latest_exit_deal) / 1_000
                current_offset = self._broker_time_offset_seconds(
                    str(getattr(latest_exit_deal, "symbol", ""))
                    or str(position.symbol)
                )
                deal_offset = self._broker_offset_for_epoch(
                    raw_exit_epoch,
                    current_offset,
                )
                outcome = _closed_position_outcome(
                    deals,
                    exit_types,
                    deal_offset,
                )
            if outcome is not None:
                response.update(outcome)
            else:
                pnl = _deal_pnl_breakdown(deals)
                response.update(pnl)
                response["transaction_cost_breakdown"] = {
                    "commission": pnl["commission"],
                    "swap": pnl["swap"],
                    "fee": pnl["fee"],
                    "total": pnl["transaction_costs"],
                }
            # Entry history can be visible a few terminal ticks before the
            # immutable exit deal.  Only an actual summarized exit is valid
            # realized-outcome evidence for downstream lifecycle consumers.
            response["realized_pnl_history_available"] = outcome is not None
            response["position_snapshot_after"] = None
        return OrderResponse(
            accepted=accepted,
            blocked=not accepted,
            block_reasons=[] if accepted else ["MT5_CLOSE_REJECTED"],
            mt5_response=response,
        )
