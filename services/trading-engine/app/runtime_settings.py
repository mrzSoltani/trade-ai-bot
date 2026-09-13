from threading import Lock
from typing import Any

from .config import Settings
from .mt5_client import Mt5Client
from .schemas import RuntimeSettingsRequest


SETTING_FIELDS = {
    "unifiedCandidateDemoExecutionEnabled": "unified_candidate_demo_execution_enabled",
    "unifiedCandidateDemoAllowRejectedExploration": "unified_candidate_demo_allow_rejected_exploration",
    "unifiedCandidateDemoMinTradeConfidence": "unified_candidate_demo_min_trade_confidence",
    "unifiedCandidateDemoMaxTradesPerDay": "unified_candidate_demo_max_trades_per_day",
    "unifiedCandidateDemoMaxOpenPositions": "unified_candidate_demo_max_open_positions",
    "unifiedCandidateDemoMaxConsecutiveLosses": "unified_candidate_demo_max_consecutive_losses",
    "unifiedCandidateDemoLossStreakCooldownMinutes": "unified_candidate_demo_loss_streak_cooldown_minutes",
    "unifiedCandidateDemoMaxDailyDrawdown": "unified_candidate_demo_max_daily_drawdown",
    "unifiedCandidateDemoMaxTotalDrawdown": "unified_candidate_demo_max_total_drawdown",
    "demoUnrestrictedExecutionEnabled": "demo_unrestricted_execution_enabled",
    "accountRiskPerTrade": "account_risk_per_trade",
    "maxDailyDrawdown": "max_daily_drawdown",
    "maxTotalDrawdown": "max_total_drawdown",
    "maxTradesPerDay": "max_trades_per_day",
    "maxOpenPositions": "max_open_positions",
    "maxConsecutiveLosses": "max_consecutive_losses",
    "minTradeConfidence": "min_trade_confidence",
    "fastScalpDemoExplorationEnabled": "fast_scalp_demo_exploration_enabled",
    "fastScalpDemoMinTradeConfidence": "fast_scalp_demo_min_trade_confidence",
    "fastScalpDemoMaxTradesPerDay": "fast_scalp_demo_max_trades_per_day",
    "fastScalpDemoMaxConsecutiveLosses": "fast_scalp_demo_max_consecutive_losses",
    "fastScalpDemoMaxDailyDrawdown": "fast_scalp_demo_max_daily_drawdown",
    "fastScalpDemoMaxTotalDrawdown": "fast_scalp_demo_max_total_drawdown",
    "rlDemoExecutionEnabled": "rl_demo_execution_enabled",
    "rlDemoMinTradeConfidence": "rl_demo_min_trade_confidence",
    "rlDemoMaxTradesPerDay": "rl_demo_max_trades_per_day",
    "rlDemoMaxConsecutiveLosses": "rl_demo_max_consecutive_losses",
    "rlDemoMaxDailyDrawdown": "rl_demo_max_daily_drawdown",
    "rlDemoMaxTotalDrawdown": "rl_demo_max_total_drawdown",
}
DEMO_ONLY_KEYS = {
    key
    for key in SETTING_FIELDS
    if key.startswith("fastScalpDemo")
    or key.startswith("rlDemo")
    or key.startswith("unifiedCandidateDemo")
}

_lock = Lock()
_revision = 0
_updated_at: str | None = None


def apply_runtime_settings(
    settings: Settings,
    client: Mt5Client,
    request: RuntimeSettingsRequest,
) -> dict[str, Any]:
    global _revision, _updated_at
    unknown = sorted(set(request.values) - set(SETTING_FIELDS))
    if unknown:
        raise ValueError(f"RUNTIME_SETTING_NOT_ALLOWED:{','.join(unknown)}")

    with _lock:
        if request.revision < _revision:
            raise ValueError("RUNTIME_SETTINGS_REVISION_STALE")
        if any(key in DEMO_ONLY_KEYS for key in request.values):
            if settings.trading_mode != "demo" or settings.live_trading_enabled:
                raise ValueError("DEMO_SETTINGS_REQUIRE_CONFIGURED_DEMO_MODE")
            account = client.account()
            if not account.get("available") or account.get("trade_mode") != "demo":
                raise ValueError("DEMO_SETTINGS_REQUIRE_ACTUAL_DEMO_ACCOUNT")

        candidate_values = settings.model_dump()
        for key, value in request.values.items():
            candidate_values[SETTING_FIELDS[key]] = value
        candidate = Settings.model_validate(candidate_values)
        for key in request.values:
            attribute = SETTING_FIELDS[key]
            setattr(settings, attribute, getattr(candidate, attribute))

        _revision = request.revision
        from datetime import datetime, timezone

        _updated_at = datetime.now(timezone.utc).isoformat()
        return {
            "applied": True,
            "revision": _revision,
            "updatedAt": _updated_at,
            "keys": sorted(request.values),
            "configuredMode": settings.trading_mode,
            "actualMode": "demo",
        }


def runtime_settings_status() -> dict[str, Any]:
    return {"revision": _revision, "updatedAt": _updated_at}
