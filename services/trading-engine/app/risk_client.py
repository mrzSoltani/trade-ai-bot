from collections.abc import Mapping
import hashlib
import json
import math
from typing import Any

from .config import Settings
from .schemas import OrderPlanRequest, OrderRequest


def _learning_canary_lineage_reasons(
    order: OrderPlanRequest | OrderRequest,
) -> list[str]:
    reasons: list[str] = []
    if order.training_symbol != order.symbol:
        reasons.append("UNIFIED_LEARNING_CANARY_TRAINING_SYMBOL_MISMATCH")
    if (
        not order.coordinator_bundle_id
        or order.model_version != order.coordinator_bundle_id
    ):
        reasons.append("UNIFIED_LEARNING_CANARY_BUNDLE_ALIAS_MISMATCH")
    versions = order.source_model_versions
    expected_keys = {"unified5m", "unified15m", "unified30m"}
    versions_valid = (
        isinstance(versions, dict)
        and set(versions) == expected_keys
        and all(
            isinstance(value, str) and 0 < len(value.strip()) <= 200
            for value in versions.values()
        )
    )
    if not versions_valid:
        reasons.append("UNIFIED_LEARNING_CANARY_SOURCE_MODELS_INVALID")
    else:
        canonical = json.dumps(
            dict(sorted(versions.items())),
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        expected_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        if order.source_model_versions_hash != expected_hash:
            reasons.append("UNIFIED_LEARNING_CANARY_SOURCE_MODELS_HASH_MISMATCH")
    if not order.decision_key:
        reasons.append("UNIFIED_LEARNING_CANARY_DECISION_KEY_REQUIRED")
    if not order.feature_vector_hash:
        reasons.append("UNIFIED_LEARNING_CANARY_FEATURE_VECTOR_HASH_REQUIRED")
    if order.state_version != "unified-market-v7":
        reasons.append("UNIFIED_LEARNING_CANARY_STATE_VERSION_MISMATCH")
    if order.feature_count != 242:
        reasons.append("UNIFIED_LEARNING_CANARY_FEATURE_COUNT_MISMATCH")
    if order.training_scope_contract != "single-symbol-supervised-v1":
        reasons.append("UNIFIED_LEARNING_CANARY_TRAINING_SCOPE_MISMATCH")
    if order.experience_use != "explicit_tagged_experience_only":
        reasons.append("UNIFIED_LEARNING_CANARY_EXPERIENCE_TAG_REQUIRED")
    return reasons


def common_execution_gate(
    order: OrderPlanRequest | OrderRequest,
    settings: Settings,
    spread_points: float | None,
    snapshot: Mapping[str, Any] | None,
) -> list[str]:
    reasons: list[str] = []
    strategy = str(getattr(order, "strategy", "standard"))
    is_fast_scalp = strategy == "fast_scalp"
    is_rl_demo = strategy == "rl_demo"
    is_unified_candidate = strategy == "unified_candidate"
    is_learning_canary = strategy == "unified_learning_canary"
    is_unified_coordinator = is_unified_candidate or is_learning_canary
    actual_is_demo = bool(
        snapshot
        and snapshot.get("actualIsDemo") is True
    )
    demo_unrestricted = bool(
        getattr(settings, "demo_unrestricted_active", False)
    )
    is_fast_scalp_demo_exploration = (
        is_fast_scalp
        and order.model_status == "rejected_exploration"
        and settings.fast_scalp_demo_exploration_enabled
        and settings.trading_mode == "demo"
        and not settings.live_trading_enabled
    )
    is_unified_candidate_demo = (
        is_unified_candidate
        and order.model_status == "trained_demo_candidate"
        and settings.unified_candidate_demo_direct_enabled
        and settings.unified_candidate_demo_execution_enabled
        and settings.trading_mode == "demo"
        and not settings.live_trading_enabled
    )
    is_learning_canary_demo = (
        is_learning_canary
        and order.model_status == "rejected_learning_canary"
        and settings.unified_learning_canary_enabled
        and settings.trading_mode == "demo"
        and not settings.live_trading_enabled
        and actual_is_demo
    )
    learning_canary_drawdown_bypass = (
        is_learning_canary_demo
        and settings.unified_learning_canary_demo_drawdown_bypass_enabled
    )
    minimum_confidence = (
        settings.unified_learning_canary_min_trade_confidence
        if is_learning_canary
        else settings.unified_candidate_demo_min_trade_confidence
        if is_unified_candidate
        else settings.fast_scalp_demo_min_trade_confidence
        if is_fast_scalp and order.model_status == "rejected_exploration"
        else settings.fast_scalp_min_trade_confidence
        if is_fast_scalp
        else settings.rl_demo_min_trade_confidence
        if is_rl_demo
        else settings.min_trade_confidence
    )
    max_trades_per_day = (
        min(48, settings.unified_learning_canary_max_trades_per_day)
        if is_learning_canary
        else min(3, settings.unified_candidate_demo_max_trades_per_day)
        if is_unified_candidate
        else settings.fast_scalp_demo_max_trades_per_day
        if is_fast_scalp_demo_exploration
        else settings.fast_scalp_max_trades_per_day
        if is_fast_scalp
        else settings.rl_demo_max_trades_per_day
        if is_rl_demo
        else settings.max_trades_per_day
    )
    max_consecutive_losses = (
        min(8, settings.unified_learning_canary_max_consecutive_losses)
        if is_learning_canary
        else min(3, settings.unified_candidate_demo_max_consecutive_losses)
        if is_unified_candidate
        else settings.fast_scalp_demo_max_consecutive_losses
        if is_fast_scalp_demo_exploration
        else settings.rl_demo_max_consecutive_losses
        if is_rl_demo
        else settings.max_consecutive_losses
    )
    max_daily_drawdown = (
        min(0.05, settings.unified_learning_canary_max_daily_drawdown)
        if is_learning_canary
        else min(0.02, settings.unified_candidate_demo_max_daily_drawdown)
        if is_unified_candidate
        else settings.fast_scalp_demo_max_daily_drawdown
        if is_fast_scalp_demo_exploration
        else settings.rl_demo_max_daily_drawdown
        if is_rl_demo
        else settings.max_daily_drawdown
    )
    max_total_drawdown = (
        min(0.12, settings.unified_learning_canary_max_total_drawdown)
        if is_learning_canary
        else min(0.08, settings.unified_candidate_demo_max_total_drawdown)
        if is_unified_candidate
        else settings.fast_scalp_demo_max_total_drawdown
        if is_fast_scalp_demo_exploration
        else settings.rl_demo_max_total_drawdown
        if is_rl_demo
        else settings.max_total_drawdown
    )
    max_open_positions = (
        min(2, settings.unified_learning_canary_max_open_positions)
        if is_learning_canary
        else min(1, settings.unified_candidate_demo_max_open_positions)
        if is_unified_candidate
        else settings.max_open_positions
    )
    if not settings.auto_trade_enabled:
        reasons.append("AUTO_TRADE_DISABLED")
    if order.symbol not in settings.allowed_symbols:
        reasons.append("SYMBOL_NOT_ALLOWED")
    allowed_model_statuses = {"evaluated", "approved_for_research"} if is_rl_demo else {"approved", "deployed"}
    if is_rl_demo and settings.rl_demo_allow_rejected_exploration:
        allowed_model_statuses.add("rejected_exploration")
    if is_fast_scalp and settings.fast_scalp_demo_exploration_enabled:
        allowed_model_statuses.add("rejected_exploration")
    if is_unified_candidate_demo:
        allowed_model_statuses.add("trained_demo_candidate")
    if is_learning_canary_demo:
        allowed_model_statuses.add("rejected_learning_canary")
    if order.model_status not in allowed_model_statuses:
        reasons.append("MODEL_NOT_APPROVED")
    if is_rl_demo:
        if not settings.rl_demo_execution_enabled:
            reasons.append("RL_DEMO_EXECUTION_DISABLED")
        if settings.trading_mode != "demo":
            reasons.append("RL_DEMO_MODE_REQUIRED")
        if settings.live_trading_enabled:
            reasons.append("RL_DEMO_REQUIRES_LIVE_DISABLED")
    if is_fast_scalp and order.model_status == "rejected_exploration":
        if not settings.fast_scalp_demo_exploration_enabled:
            reasons.append("FAST_SCALP_DEMO_EXPLORATION_DISABLED")
        if settings.trading_mode != "demo":
            reasons.append("FAST_SCALP_DEMO_MODE_REQUIRED")
        if settings.live_trading_enabled:
            reasons.append("FAST_SCALP_DEMO_REQUIRES_LIVE_DISABLED")
    if is_unified_candidate:
        plan_contract = str(
            getattr(order, "execution_plan_contract_version", "") or ""
        )
        planned_risk_distance = getattr(order, "risk_distance", None)
        planned_target_distance = getattr(order, "target_distance", None)
        if plan_contract != "unified-cost-aware-order-plan-v1":
            reasons.append("UNIFIED_EXECUTION_PLAN_CONTRACT_MISMATCH")
        if (
            not isinstance(planned_risk_distance, (int, float))
            or isinstance(planned_risk_distance, bool)
            or not math.isfinite(float(planned_risk_distance))
            or float(planned_risk_distance) <= 0
        ):
            reasons.append("UNIFIED_PLANNED_RISK_DISTANCE_INVALID")
        if (
            not isinstance(planned_target_distance, (int, float))
            or isinstance(planned_target_distance, bool)
            or not math.isfinite(float(planned_target_distance))
            or float(planned_target_distance) <= 0
        ):
            reasons.append("UNIFIED_PLANNED_TARGET_DISTANCE_INVALID")
        if (
            isinstance(planned_risk_distance, (int, float))
            and not isinstance(planned_risk_distance, bool)
            and isinstance(planned_target_distance, (int, float))
            and not isinstance(planned_target_distance, bool)
            and math.isfinite(float(planned_risk_distance))
            and math.isfinite(float(planned_target_distance))
            and float(planned_risk_distance) > 0
            and (
                float(planned_target_distance)
                < (
                    settings.minimum_effective_risk_reward
                    * float(planned_risk_distance)
                )
                or float(planned_target_distance)
                > (20 * float(planned_risk_distance))
            )
        ):
            reasons.append("UNIFIED_PLANNED_RISK_REWARD_INVALID")
        candidate_magic = int(
            getattr(
                settings,
                "unified_candidate_mt5_magic",
                getattr(settings, "mt5_magic", 0),
            )
        )
        bot_magic = int(getattr(settings, "mt5_magic", 0))
        smoke_magic = int(getattr(settings, "demo_smoke_test_magic", -1))
        if candidate_magic <= 0 or candidate_magic == bot_magic:
            reasons.append("UNIFIED_CANDIDATE_MAGIC_MUST_DIFFER_FROM_BOT_MAGIC")
        if candidate_magic == smoke_magic:
            reasons.append("UNIFIED_CANDIDATE_MAGIC_MUST_DIFFER_FROM_SMOKE_MAGIC")
        if not settings.unified_candidate_demo_direct_enabled:
            reasons.append("UNIFIED_CANDIDATE_DEMO_DIRECT_DISABLED")
        if not settings.unified_candidate_demo_execution_enabled:
            reasons.append("UNIFIED_CANDIDATE_DEMO_EXECUTION_DISABLED")
        if order.model_status != "trained_demo_candidate":
            reasons.append(
                "UNIFIED_CANDIDATE_QUALITY_PASSED_STATUS_REQUIRED"
            )
        if order.model_status == "rejected_exploration":
            reasons.append("UNIFIED_CANDIDATE_REJECTED_EXECUTION_FORBIDDEN")
        if settings.trading_mode != "demo":
            reasons.append("UNIFIED_CANDIDATE_DEMO_MODE_REQUIRED")
        if settings.live_trading_enabled:
            reasons.append("UNIFIED_CANDIDATE_REQUIRES_LIVE_DISABLED")
    if is_learning_canary:
        plan_contract = str(
            getattr(order, "execution_plan_contract_version", "") or ""
        )
        if plan_contract != "unified-cost-aware-order-plan-v1":
            reasons.append("UNIFIED_EXECUTION_PLAN_CONTRACT_MISMATCH")
        planned_risk_distance = getattr(order, "risk_distance", None)
        planned_target_distance = getattr(order, "target_distance", None)
        if (
            not isinstance(planned_risk_distance, (int, float))
            or isinstance(planned_risk_distance, bool)
            or not math.isfinite(float(planned_risk_distance))
            or float(planned_risk_distance) <= 0
        ):
            reasons.append("UNIFIED_PLANNED_RISK_DISTANCE_INVALID")
        if (
            not isinstance(planned_target_distance, (int, float))
            or isinstance(planned_target_distance, bool)
            or not math.isfinite(float(planned_target_distance))
            or float(planned_target_distance) <= 0
        ):
            reasons.append("UNIFIED_PLANNED_TARGET_DISTANCE_INVALID")
        if (
            isinstance(planned_risk_distance, (int, float))
            and not isinstance(planned_risk_distance, bool)
            and isinstance(planned_target_distance, (int, float))
            and not isinstance(planned_target_distance, bool)
            and math.isfinite(float(planned_risk_distance))
            and math.isfinite(float(planned_target_distance))
            and float(planned_risk_distance) > 0
            and (
                float(planned_target_distance)
                < settings.minimum_effective_risk_reward
                * float(planned_risk_distance)
                or float(planned_target_distance)
                > 20 * float(planned_risk_distance)
            )
        ):
            reasons.append("UNIFIED_PLANNED_RISK_REWARD_INVALID")
        reasons.extend(_learning_canary_lineage_reasons(order))
        canary_magic = int(settings.unified_learning_canary_mt5_magic)
        reserved_magics = {
            int(settings.mt5_magic),
            int(settings.unified_candidate_mt5_magic),
            int(settings.demo_smoke_test_magic),
        }
        if canary_magic <= 0 or canary_magic in reserved_magics:
            reasons.append("UNIFIED_LEARNING_CANARY_MAGIC_NOT_ISOLATED")
        if not settings.unified_learning_canary_enabled:
            reasons.append("UNIFIED_LEARNING_CANARY_DISABLED")
        if order.model_status != "rejected_learning_canary":
            reasons.append("UNIFIED_LEARNING_CANARY_STATUS_REQUIRED")
        if settings.trading_mode != "demo":
            reasons.append("UNIFIED_LEARNING_CANARY_DEMO_MODE_REQUIRED")
        if settings.live_trading_enabled:
            reasons.append("UNIFIED_LEARNING_CANARY_REQUIRES_LIVE_DISABLED")
        if not actual_is_demo:
            reasons.append("MT5_DEMO_ACCOUNT_REQUIRED")
    if order.confidence < minimum_confidence:
        reasons.append("SIGNAL_CONFIDENCE_TOO_LOW")
    if order.is_news_blackout:
        reasons.append("NEWS_BLACKOUT_ACTIVE")
    if order.market_data_age_seconds > settings.stale_market_data_max_seconds:
        reasons.append("MARKET_DATA_STALE")
    if order.news_required and (
        order.news_data_age_seconds is None
        or order.news_data_age_seconds > settings.stale_news_data_max_seconds
    ):
        reasons.append("NEWS_DATA_STALE")
    if (
        spread_points is None
        or not math.isfinite(float(spread_points))
        or float(spread_points) < 0
    ):
        reasons.append("SPREAD_UNAVAILABLE")
    elif spread_points > settings.max_spread_for(order.symbol, strategy):
        reasons.append("SPREAD_TOO_HIGH")

    required_snapshot_fields = {
        "balance",
        "equity",
        "openPositions",
        "tradesToday",
        "consecutiveLosses",
        "dailyDrawdown",
        "totalDrawdown",
        "timestamp",
    }
    snapshot_available = bool(
        snapshot
        and snapshot.get("available") is True
    )
    if not snapshot_available:
        reasons.append("RISK_SNAPSHOT_UNAVAILABLE")
    else:
        missing = required_snapshot_fields.difference(snapshot)
        numeric_fields = required_snapshot_fields.difference({"timestamp"})
        invalid_numeric = any(
            not isinstance(snapshot.get(field), (int, float))
            or isinstance(snapshot.get(field), bool)
            or not math.isfinite(float(snapshot[field]))
            or float(snapshot[field]) < 0
            for field in numeric_fields
            if field in snapshot
        )
        if missing or invalid_numeric or not str(snapshot.get("timestamp", "")):
            reasons.append("RISK_SNAPSHOT_INCOMPLETE")

    # Demo-unrestricted is a lab convenience for legacy lanes only.  The
    # unified candidate is an isolated, auditable Demo cohort and must retain
    # its own activity/drawdown limits even while that global lab switch is on.
    enforce_activity_limits = not demo_unrestricted or is_unified_coordinator
    if (
        snapshot_available
        and "RISK_SNAPSHOT_INCOMPLETE" not in reasons
        and enforce_activity_limits
    ):
        if int(snapshot.get("openPositions", 0)) >= max_open_positions:
            reasons.append("MAX_OPEN_POSITIONS_REACHED")
        if int(snapshot.get("tradesToday", 0)) >= max_trades_per_day:
            reasons.append("MAX_TRADES_PER_DAY_REACHED")
        raw_consecutive_losses = int(
            snapshot.get("consecutiveLosses", 0)
        )
        effective_consecutive_losses = raw_consecutive_losses
        candidate_demo_cooldown_context = (
            is_unified_coordinator
            and settings.trading_mode == "demo"
            and not settings.live_trading_enabled
            and actual_is_demo
        )
        candidate_effective_value = snapshot.get(
            "effectiveConsecutiveLosses"
        )
        if (
            candidate_demo_cooldown_context
            and isinstance(candidate_effective_value, (int, float))
            and not isinstance(candidate_effective_value, bool)
            and math.isfinite(float(candidate_effective_value))
            and float(candidate_effective_value) >= 0
        ):
            effective_consecutive_losses = int(candidate_effective_value)
        if effective_consecutive_losses >= max_consecutive_losses:
            reasons.append("MAX_CONSECUTIVE_LOSSES_REACHED")
        if not learning_canary_drawdown_bypass:
            if float(snapshot.get("dailyDrawdown", 0.0)) >= max_daily_drawdown:
                reasons.append("MAX_DAILY_DRAWDOWN_REACHED")
            if float(snapshot.get("totalDrawdown", 0.0)) >= max_total_drawdown:
                reasons.append("MAX_TOTAL_DRAWDOWN_REACHED")
    return reasons


def local_execution_gate(
    order: OrderRequest,
    settings: Settings,
    spread_points: float | None,
    snapshot: Mapping[str, Any] | None = None,
) -> list[str]:
    reasons = common_execution_gate(order, settings, spread_points, snapshot)
    if not order.risk_check_passed:
        reasons.append("RISK_CHECK_REQUIRED")
    if order.lot > settings.max_order_lot:
        reasons.append("MAX_ORDER_LOT_EXCEEDED")
    if order.stop_loss <= 0:
        reasons.append("STOP_LOSS_REQUIRED")
    if settings.require_take_profit and order.take_profit is None:
        reasons.append("TAKE_PROFIT_REQUIRED")
    return list(dict.fromkeys(reasons))
