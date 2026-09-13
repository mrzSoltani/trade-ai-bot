import unittest
import time
import base64
import hashlib
import hmac
import json
from concurrent.futures import ThreadPoolExecutor
from threading import RLock
from types import SimpleNamespace

from app.mt5_client import (
    _closed_position_outcome,
    _effective_risk_reward,
    _final_cash_risk_reasons,
    _mt5_comment,
    _normalize_volume,
    _risk_reward_reasons,
    _round_target_away_from_entry,
    _serialized_mt5_call,
    _worst_case_entry,
)
from app.risk_client import common_execution_gate, local_execution_gate
from app.execution_guard import (
    RISK_AUTHORIZATION_POLICY_VERSION,
    verify_risk_authorization,
)


def settings(**overrides):
    values = {
        "auto_trade_enabled": True,
        "mt5_magic": 115001,
        "unified_candidate_mt5_magic": 115101,
        "demo_smoke_test_magic": 9115001,
        "allowed_symbols": {"EURUSD"},
        "min_trade_confidence": 0.72,
        "stale_market_data_max_seconds": 120,
        "stale_news_data_max_seconds": 1800,
        "max_open_positions": 1,
        "max_trades_per_day": 3,
        "max_consecutive_losses": 3,
        "max_daily_drawdown": 0.02,
        "max_total_drawdown": 0.08,
        "max_order_lot": 0.01,
        "require_take_profit": True,
        "minimum_effective_risk_reward": 2.0,
        "max_spread_for": lambda _symbol, _strategy="standard": 25,
        "rl_demo_execution_enabled": False,
        "rl_demo_allow_rejected_exploration": False,
        "rl_demo_min_trade_confidence": 0.22,
        "rl_demo_max_trades_per_day": 32,
        "rl_demo_max_consecutive_losses": 4,
        "rl_demo_max_daily_drawdown": 0.04,
        "rl_demo_max_total_drawdown": 0.12,
        "fast_scalp_demo_exploration_enabled": False,
        "fast_scalp_min_trade_confidence": 0.60,
        "fast_scalp_demo_min_trade_confidence": 0.45,
        "fast_scalp_max_trades_per_day": 12,
        "fast_scalp_demo_max_trades_per_day": 96,
        "fast_scalp_demo_max_consecutive_losses": 12,
        "fast_scalp_demo_max_daily_drawdown": 0.10,
        "fast_scalp_demo_max_total_drawdown": 0.20,
        "unified_candidate_demo_direct_enabled": False,
        "unified_candidate_demo_execution_enabled": False,
        "unified_candidate_demo_allow_rejected_exploration": False,
        "unified_candidate_demo_min_trade_confidence": 0.20,
        "unified_candidate_demo_max_trades_per_day": 200,
        "unified_candidate_demo_max_open_positions": 8,
        "unified_candidate_demo_max_consecutive_losses": 25,
        "unified_candidate_demo_max_daily_drawdown": 0.10,
        "unified_candidate_demo_max_total_drawdown": 0.20,
        "unified_learning_canary_mt5_magic": 115201,
        "unified_learning_canary_enabled": False,
        "unified_learning_canary_demo_drawdown_bypass_enabled": False,
        "unified_learning_canary_min_trade_confidence": 0.20,
        "unified_learning_canary_max_trades_per_day": 48,
        "unified_learning_canary_max_open_positions": 2,
        "unified_learning_canary_max_consecutive_losses": 8,
        "unified_learning_canary_max_daily_drawdown": 0.05,
        "unified_learning_canary_max_total_drawdown": 0.12,
        "trading_mode": "demo",
        "live_trading_enabled": False,
        "demo_unrestricted_active": False,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def plan(**overrides):
    values = {
        "symbol": "EURUSD",
        "model_status": "approved",
        "confidence": 0.8,
        "is_news_blackout": False,
        "market_data_age_seconds": 1,
        "news_required": False,
        "news_data_age_seconds": None,
        "risk_distance": 1.0,
        "target_distance": 2.5,
        "execution_plan_contract_version":
            "unified-cost-aware-order-plan-v1",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def risk_snapshot(**overrides):
    values = {
        "available": True,
        "balance": 10_000.0,
        "equity": 10_000.0,
        "openPositions": 0,
        "tradesToday": 0,
        "consecutiveLosses": 0,
        "dailyDrawdown": 0.0,
        "totalDrawdown": 0.0,
        "timestamp": "2026-07-23T19:00:00+00:00",
        "actualIsDemo": True,
    }
    values.update(overrides)
    return values


def learning_canary_plan(**overrides):
    source_model_versions = {
        "unified5m": "eurusd-5m-rejected-v1",
        "unified15m": "eurusd-15m-rejected-v1",
        "unified30m": "eurusd-30m-rejected-v1",
    }
    canonical = json.dumps(
        dict(sorted(source_model_versions.items())),
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    values = {
        "strategy": "unified_learning_canary",
        "model_status": "rejected_learning_canary",
        "model_version": "bundle-eurusd-rejected-v1",
        "training_symbol": "EURUSD",
        "coordinator_bundle_id": "bundle-eurusd-rejected-v1",
        "source_model_versions": source_model_versions,
        "source_model_versions_hash": hashlib.sha256(
            canonical.encode("utf-8")
        ).hexdigest(),
        "decision_key": "unified:eurusd:learning_canary",
        "feature_vector_hash": "a" * 64,
        "state_version": "unified-market-v7",
        "feature_count": 242,
        "training_scope_contract": "single-symbol-supervised-v1",
        "experience_use": "explicit_tagged_experience_only",
        "confidence": 0.30,
    }
    values.update(overrides)
    return plan(**values)


def authorized_learning_canary_order(actual_is_demo):
    now = int(time.time())
    secret = "unit-test-internal-secret-long-enough"
    order = SimpleNamespace(
        execution_id="exec_v1_0123456789abcdef0123456789abcdef",
        signal_id="signal:canary:1",
        symbol="EURUSD",
        direction="buy",
        lot=0.01,
        stop_loss=1.099,
        take_profit=1.102,
        confidence=0.30,
        model_version="bundle-eurusd-rejected-v1",
        model_status="rejected_learning_canary",
        strategy="unified_learning_canary",
        comment="ucan-0123456789abcd",
        training_symbol="EURUSD",
        coordinator_bundle_id="bundle-eurusd-rejected-v1",
        source_model_versions_hash="a" * 64,
        decision_key="unified:eurusd:learning_canary",
        feature_vector_hash="b" * 64,
        state_version="unified-market-v7",
        feature_count=242,
        training_scope_contract="single-symbol-supervised-v1",
    )
    claims = {
        "version": 1,
        "policyVersion": RISK_AUTHORIZATION_POLICY_VERSION,
        "riskDecisionId": "risk_v1_test",
        "nonce": order.execution_id,
        "issuedAt": now,
        "expiresAt": now + 30,
        "allowed": True,
        "accountMode": "demo",
        "signalId": order.signal_id,
        "symbol": order.symbol,
        "direction": order.direction,
        "lot": order.lot,
        "entryPrice": 1.10,
        "stopLoss": order.stop_loss,
        "takeProfit": order.take_profit,
        "confidence": order.confidence,
        "modelVersion": order.model_version,
        "modelStatus": order.model_status,
        "strategy": order.strategy,
        "trainingSymbol": order.training_symbol,
        "coordinatorBundleId": order.coordinator_bundle_id,
        "sourceModelVersionsHash": order.source_model_versions_hash,
        "decisionKey": order.decision_key,
        "featureVectorHash": order.feature_vector_hash,
        "stateVersion": order.state_version,
        "featureCount": order.feature_count,
        "trainingScopeContract": order.training_scope_contract,
        "executionComment": order.comment,
        "riskSnapshotTimestamp": time.strftime(
            "%Y-%m-%dT%H:%M:%SZ",
            time.gmtime(now),
        ),
        "requestHash": "c" * 64,
    }
    if actual_is_demo is not None:
        claims["actualIsDemo"] = actual_is_demo
    payload = base64.urlsafe_b64encode(
        json.dumps(claims, separators=(",", ":")).encode("utf-8")
    ).rstrip(b"=").decode("ascii")
    signature = base64.urlsafe_b64encode(
        hmac.new(
            secret.encode("utf-8"),
            payload.encode("ascii"),
            hashlib.sha256,
        ).digest()
    ).rstrip(b"=").decode("ascii")
    order.risk_authorization = f"{payload}.{signature}"
    return order, secret, now


class ExecutionGateTests(unittest.TestCase):
    def test_final_tick_cash_risk_is_recomputed_against_current_equity(self) -> None:
        reasons, stop_risk, budget = _final_cash_risk_reasons(
            -125.0,
            10_000.0,
            0.01,
        )
        self.assertEqual(reasons, ["FINAL_STOP_RISK_EXCEEDS_CURRENT_BUDGET"])
        self.assertEqual(stop_risk, 125.0)
        self.assertEqual(budget, 100.0)

        reasons, stop_risk, budget = _final_cash_risk_reasons(
            -99.0,
            10_000.0,
            0.01,
        )
        self.assertEqual(reasons, [])
        self.assertEqual(stop_risk, 99.0)
        self.assertEqual(budget, 100.0)

    def test_blocks_unapproved_or_stale_signal(self) -> None:
        reasons = common_execution_gate(
            plan(model_status="trained", market_data_age_seconds=121),
            settings(),
            10,
            risk_snapshot(),
        )
        self.assertIn("MODEL_NOT_APPROVED", reasons)
        self.assertIn("MARKET_DATA_STALE", reasons)

    def test_blocks_account_limits_and_news_blackout(self) -> None:
        reasons = common_execution_gate(
            plan(is_news_blackout=True),
            settings(),
            10,
            risk_snapshot(
                openPositions=1,
                tradesToday=3,
                consecutiveLosses=3,
                dailyDrawdown=0.02,
                totalDrawdown=0.08,
            ),
        )
        self.assertIn("NEWS_BLACKOUT_ACTIVE", reasons)
        self.assertIn("MAX_OPEN_POSITIONS_REACHED", reasons)
        self.assertIn("MAX_DAILY_DRAWDOWN_REACHED", reasons)

    def test_unrestricted_demo_bypasses_soft_limits_only(self) -> None:
        reasons = common_execution_gate(
            plan(is_news_blackout=False, confidence=0.0),
            settings(demo_unrestricted_active=True),
            10,
            risk_snapshot(
                openPositions=100,
                tradesToday=10_000,
                consecutiveLosses=100,
                dailyDrawdown=1.0,
                totalDrawdown=1.0,
            ),
        )
        self.assertIn("SIGNAL_CONFIDENCE_TOO_LOW", reasons)
        blackout = common_execution_gate(
            plan(is_news_blackout=True),
            settings(demo_unrestricted_active=True),
            10,
            risk_snapshot(),
        )
        self.assertIn("NEWS_BLACKOUT_ACTIVE", blackout)
        stale = common_execution_gate(
            plan(market_data_age_seconds=121),
            settings(demo_unrestricted_active=True),
            10,
            risk_snapshot(),
        )
        self.assertIn("MARKET_DATA_STALE", stale)

    def test_order_gate_requires_server_side_risk_approval(self) -> None:
        order = plan(
            risk_check_passed=False,
            lot=0.01,
            stop_loss=1.0,
            take_profit=2.0,
        )
        reasons = local_execution_gate(
            order,
            settings(),
            10,
            risk_snapshot(),
        )
        self.assertIn("RISK_CHECK_REQUIRED", reasons)

    def test_rl_policy_requires_explicit_demo_only_switch(self) -> None:
        blocked = common_execution_gate(
            plan(strategy="rl_demo", model_status="evaluated", confidence=0.3),
            settings(),
            10,
            risk_snapshot(),
        )
        self.assertIn("RL_DEMO_EXECUTION_DISABLED", blocked)
        allowed = common_execution_gate(
            plan(strategy="rl_demo", model_status="evaluated", confidence=0.3),
            settings(rl_demo_execution_enabled=True),
            10,
            risk_snapshot(),
        )
        self.assertEqual(allowed, [])

    def test_rl_policy_can_never_use_live_mode(self) -> None:
        reasons = common_execution_gate(
            plan(strategy="rl_demo", model_status="evaluated", confidence=0.3),
            settings(rl_demo_execution_enabled=True, trading_mode="live", live_trading_enabled=True),
            10,
            risk_snapshot(),
        )
        self.assertIn("RL_DEMO_MODE_REQUIRED", reasons)
        self.assertIn("RL_DEMO_REQUIRES_LIVE_DISABLED", reasons)

    def test_rl_demo_uses_its_independent_drawdown_and_loss_caps(self) -> None:
        allowed = common_execution_gate(
            plan(strategy="rl_demo", model_status="evaluated", confidence=0.3),
            settings(rl_demo_execution_enabled=True),
            10,
            risk_snapshot(
                tradesToday=10,
                consecutiveLosses=3,
                dailyDrawdown=0.03,
                totalDrawdown=0.10,
            ),
        )
        self.assertEqual(allowed, [])
        blocked = common_execution_gate(
            plan(strategy="rl_demo", model_status="evaluated", confidence=0.3),
            settings(rl_demo_execution_enabled=True),
            10,
            risk_snapshot(
                tradesToday=10,
                consecutiveLosses=4,
                dailyDrawdown=0.04,
                totalDrawdown=0.12,
            ),
        )
        self.assertIn("MAX_CONSECUTIVE_LOSSES_REACHED", blocked)
        self.assertIn("MAX_DAILY_DRAWDOWN_REACHED", blocked)
        self.assertIn("MAX_TOTAL_DRAWDOWN_REACHED", blocked)

    def test_rejected_rl_policy_requires_separate_demo_exploration_switch(self) -> None:
        blocked = common_execution_gate(
            plan(strategy="rl_demo", model_status="rejected_exploration", confidence=0.3),
            settings(rl_demo_execution_enabled=True),
            10,
            risk_snapshot(),
        )
        self.assertIn("MODEL_NOT_APPROVED", blocked)
        allowed = common_execution_gate(
            plan(strategy="rl_demo", model_status="rejected_exploration", confidence=0.3),
            settings(
                rl_demo_execution_enabled=True,
                rl_demo_allow_rejected_exploration=True,
            ),
            10,
            risk_snapshot(),
        )
        self.assertEqual(allowed, [])

    def test_rejected_rl_exploration_can_never_use_live_mode(self) -> None:
        reasons = common_execution_gate(
            plan(strategy="rl_demo", model_status="rejected_exploration", confidence=0.3),
            settings(
                rl_demo_execution_enabled=True,
                rl_demo_allow_rejected_exploration=True,
                trading_mode="live",
                live_trading_enabled=True,
            ),
            10,
            risk_snapshot(),
        )
        self.assertIn("RL_DEMO_MODE_REQUIRED", reasons)
        self.assertIn("RL_DEMO_REQUIRES_LIVE_DISABLED", reasons)

    def test_rejected_fast_scalp_candidate_requires_explicit_demo_switch(self) -> None:
        blocked = common_execution_gate(
            plan(strategy="fast_scalp", model_status="rejected_exploration", confidence=0.7),
            settings(),
            10,
            risk_snapshot(),
        )
        self.assertIn("MODEL_NOT_APPROVED", blocked)
        allowed = common_execution_gate(
            plan(strategy="fast_scalp", model_status="rejected_exploration", confidence=0.7),
            settings(fast_scalp_demo_exploration_enabled=True),
            10,
            risk_snapshot(),
        )
        self.assertEqual(allowed, [])

    def test_rejected_fast_scalp_candidate_can_never_use_live_mode(self) -> None:
        reasons = common_execution_gate(
            plan(strategy="fast_scalp", model_status="rejected_exploration", confidence=0.7),
            settings(
                fast_scalp_demo_exploration_enabled=True,
                trading_mode="live",
                live_trading_enabled=True,
            ),
            10,
            risk_snapshot(),
        )
        self.assertIn("FAST_SCALP_DEMO_MODE_REQUIRED", reasons)
        self.assertIn("FAST_SCALP_DEMO_REQUIRES_LIVE_DISABLED", reasons)

    def test_demo_exploration_has_separate_activity_caps(self) -> None:
        allowed = common_execution_gate(
            plan(strategy="fast_scalp", model_status="rejected_exploration", confidence=0.7),
            settings(fast_scalp_demo_exploration_enabled=True),
            10,
            risk_snapshot(
                tradesToday=12,
                consecutiveLosses=3,
                dailyDrawdown=0.03,
                totalDrawdown=0.09,
            ),
        )
        self.assertNotIn("MAX_TRADES_PER_DAY_REACHED", allowed)
        self.assertNotIn("MAX_CONSECUTIVE_LOSSES_REACHED", allowed)
        self.assertNotIn("MAX_DAILY_DRAWDOWN_REACHED", allowed)
        self.assertNotIn("MAX_TOTAL_DRAWDOWN_REACHED", allowed)
        blocked = common_execution_gate(
            plan(strategy="fast_scalp", model_status="rejected_exploration", confidence=0.7),
            settings(fast_scalp_demo_exploration_enabled=True),
            10,
            risk_snapshot(
                tradesToday=96,
                consecutiveLosses=12,
                dailyDrawdown=0.10,
                totalDrawdown=0.20,
            ),
        )
        self.assertIn("MAX_TRADES_PER_DAY_REACHED", blocked)
        self.assertIn("MAX_CONSECUTIVE_LOSSES_REACHED", blocked)
        self.assertIn("MAX_DAILY_DRAWDOWN_REACHED", blocked)
        self.assertIn("MAX_TOTAL_DRAWDOWN_REACHED", blocked)

    def test_unified_candidate_requires_explicit_demo_only_switch(self) -> None:
        blocked = common_execution_gate(
            plan(strategy="unified_candidate", model_status="trained_demo_candidate", confidence=0.3),
            settings(),
            10,
            risk_snapshot(),
        )
        self.assertIn("UNIFIED_CANDIDATE_DEMO_DIRECT_DISABLED", blocked)
        self.assertIn("UNIFIED_CANDIDATE_DEMO_EXECUTION_DISABLED", blocked)
        allowed = common_execution_gate(
            plan(strategy="unified_candidate", model_status="trained_demo_candidate", confidence=0.3),
            settings(
                unified_candidate_demo_direct_enabled=True,
                unified_candidate_demo_execution_enabled=True,
            ),
            10,
            risk_snapshot(openPositions=0, tradesToday=0),
        )
        self.assertEqual(allowed, [])
        rejected = common_execution_gate(
            plan(
                strategy="unified_candidate",
                model_status="rejected_exploration",
                confidence=0.3,
            ),
            settings(
                unified_candidate_demo_direct_enabled=True,
                unified_candidate_demo_execution_enabled=True,
            ),
            10,
            risk_snapshot(),
        )
        self.assertIn(
            "UNIFIED_CANDIDATE_QUALITY_PASSED_STATUS_REQUIRED",
            rejected,
        )
        self.assertIn("MODEL_NOT_APPROVED", rejected)
        contract_mismatch = common_execution_gate(
            plan(
                strategy="unified_candidate",
                model_status="trained_demo_candidate",
                confidence=0.3,
                execution_plan_contract_version="legacy-plan",
            ),
            settings(
                unified_candidate_demo_direct_enabled=True,
                unified_candidate_demo_execution_enabled=True,
            ),
            10,
            risk_snapshot(),
        )
        self.assertIn(
            "UNIFIED_EXECUTION_PLAN_CONTRACT_MISMATCH",
            contract_mismatch,
        )

    def test_unified_candidate_keeps_independent_caps_in_unrestricted_demo(self) -> None:
        reasons = common_execution_gate(
            plan(
                strategy="unified_candidate",
                model_status="trained_demo_candidate",
                confidence=0.3,
            ),
            settings(
                unified_candidate_demo_direct_enabled=True,
                unified_candidate_demo_execution_enabled=True,
                demo_unrestricted_active=True,
            ),
            10,
            risk_snapshot(
                openPositions=1,
                tradesToday=3,
                consecutiveLosses=3,
                dailyDrawdown=0.02,
                totalDrawdown=0.08,
            ),
        )
        self.assertIn("MAX_OPEN_POSITIONS_REACHED", reasons)
        self.assertIn("MAX_TRADES_PER_DAY_REACHED", reasons)
        self.assertIn("MAX_CONSECUTIVE_LOSSES_REACHED", reasons)
        self.assertIn("MAX_DAILY_DRAWDOWN_REACHED", reasons)
        self.assertIn("MAX_TOTAL_DRAWDOWN_REACHED", reasons)

    def test_learning_canary_drawdown_bypass_is_default_off(self) -> None:
        reasons = common_execution_gate(
            learning_canary_plan(),
            settings(unified_learning_canary_enabled=True),
            10,
            risk_snapshot(dailyDrawdown=0.50, totalDrawdown=0.50),
        )

        self.assertIn("MAX_DAILY_DRAWDOWN_REACHED", reasons)
        self.assertIn("MAX_TOTAL_DRAWDOWN_REACHED", reasons)

    def test_learning_canary_bypasses_only_drawdown_on_actual_demo(self) -> None:
        canary_settings = settings(
            unified_learning_canary_enabled=True,
            unified_learning_canary_demo_drawdown_bypass_enabled=True,
        )
        allowed = common_execution_gate(
            learning_canary_plan(),
            canary_settings,
            10,
            risk_snapshot(dailyDrawdown=0.50, totalDrawdown=0.50),
        )
        activity_blocked = common_execution_gate(
            learning_canary_plan(),
            canary_settings,
            10,
            risk_snapshot(
                openPositions=2,
                tradesToday=48,
                consecutiveLosses=8,
                dailyDrawdown=0.50,
                totalDrawdown=0.50,
            ),
        )

        self.assertEqual(allowed, [])
        self.assertNotIn("MAX_DAILY_DRAWDOWN_REACHED", activity_blocked)
        self.assertNotIn("MAX_TOTAL_DRAWDOWN_REACHED", activity_blocked)
        self.assertIn("MAX_OPEN_POSITIONS_REACHED", activity_blocked)
        self.assertIn("MAX_TRADES_PER_DAY_REACHED", activity_blocked)
        self.assertIn("MAX_CONSECUTIVE_LOSSES_REACHED", activity_blocked)

    def test_learning_canary_bypass_fails_closed_outside_actual_demo(self) -> None:
        enabled = settings(
            unified_learning_canary_enabled=True,
            unified_learning_canary_demo_drawdown_bypass_enabled=True,
        )
        actual_live = common_execution_gate(
            learning_canary_plan(),
            enabled,
            10,
            risk_snapshot(
                actualIsDemo=False,
                dailyDrawdown=0.50,
                totalDrawdown=0.50,
            ),
        )
        configured_live = common_execution_gate(
            learning_canary_plan(),
            settings(
                unified_learning_canary_enabled=True,
                unified_learning_canary_demo_drawdown_bypass_enabled=True,
                trading_mode="live",
                live_trading_enabled=True,
            ),
            10,
            risk_snapshot(dailyDrawdown=0.50, totalDrawdown=0.50),
        )

        self.assertIn("MT5_DEMO_ACCOUNT_REQUIRED", actual_live)
        self.assertIn("MAX_DAILY_DRAWDOWN_REACHED", actual_live)
        self.assertIn("MAX_TOTAL_DRAWDOWN_REACHED", actual_live)
        self.assertIn(
            "UNIFIED_LEARNING_CANARY_DEMO_MODE_REQUIRED",
            configured_live,
        )
        self.assertIn(
            "UNIFIED_LEARNING_CANARY_REQUIRES_LIVE_DISABLED",
            configured_live,
        )
        self.assertIn("MAX_DAILY_DRAWDOWN_REACHED", configured_live)
        self.assertIn("MAX_TOTAL_DRAWDOWN_REACHED", configured_live)

    def test_learning_canary_bypass_cannot_relax_candidate_drawdown(self) -> None:
        reasons = common_execution_gate(
            plan(
                strategy="unified_candidate",
                model_status="trained_demo_candidate",
                confidence=0.30,
            ),
            settings(
                unified_candidate_demo_direct_enabled=True,
                unified_candidate_demo_execution_enabled=True,
                unified_learning_canary_demo_drawdown_bypass_enabled=True,
            ),
            10,
            risk_snapshot(dailyDrawdown=0.02, totalDrawdown=0.08),
        )

        self.assertIn("MAX_DAILY_DRAWDOWN_REACHED", reasons)
        self.assertIn("MAX_TOTAL_DRAWDOWN_REACHED", reasons)

    def test_learning_canary_authorization_requires_signed_actual_demo(self) -> None:
        actual_demo, secret, now = authorized_learning_canary_order(True)
        claims, reasons = verify_risk_authorization(
            actual_demo,
            secret,
            "demo",
            now_epoch=now,
        )
        self.assertIsNotNone(claims)
        self.assertEqual(reasons, [])

        for actual_is_demo in (False, None):
            order, order_secret, order_now = authorized_learning_canary_order(
                actual_is_demo
            )
            invalid_claims, invalid_reasons = verify_risk_authorization(
                order,
                order_secret,
                "demo",
                now_epoch=order_now,
            )
            self.assertIsNone(invalid_claims)
            self.assertIn(
                "RISK_AUTHORIZATION_ACTUALISDEMO_MISMATCH",
                invalid_reasons,
            )

    def test_unified_candidate_demo_uses_cooled_effective_loss_streak(self) -> None:
        reasons = common_execution_gate(
            plan(
                strategy="unified_candidate",
                model_status="trained_demo_candidate",
                confidence=0.3,
            ),
            settings(
                unified_candidate_demo_direct_enabled=True,
                unified_candidate_demo_execution_enabled=True,
            ),
            10,
            risk_snapshot(
                consecutiveLosses=25,
                effectiveConsecutiveLosses=0,
                actualIsDemo=True,
            ),
        )

        self.assertNotIn("MAX_CONSECUTIVE_LOSSES_REACHED", reasons)

    def test_unified_candidate_cooldown_never_relaxes_live_or_actual_live(self) -> None:
        configured_live = common_execution_gate(
            plan(
                strategy="unified_candidate",
                model_status="trained_demo_candidate",
                confidence=0.3,
            ),
            settings(
                unified_candidate_demo_direct_enabled=True,
                unified_candidate_demo_execution_enabled=True,
                trading_mode="live",
                live_trading_enabled=True,
            ),
            10,
            risk_snapshot(
                consecutiveLosses=25,
                effectiveConsecutiveLosses=0,
                actualIsDemo=True,
            ),
        )
        actual_live = common_execution_gate(
            plan(
                strategy="unified_candidate",
                model_status="trained_demo_candidate",
                confidence=0.3,
            ),
            settings(
                unified_candidate_demo_direct_enabled=True,
                unified_candidate_demo_execution_enabled=True,
            ),
            10,
            risk_snapshot(
                consecutiveLosses=25,
                effectiveConsecutiveLosses=0,
                actualIsDemo=False,
            ),
        )

        self.assertIn("MAX_CONSECUTIVE_LOSSES_REACHED", configured_live)
        self.assertIn("MAX_CONSECUTIVE_LOSSES_REACHED", actual_live)

    def test_rejected_unified_candidate_is_forbidden_even_with_stale_demo_opt_in(self) -> None:
        blocked = common_execution_gate(
            plan(
                strategy="unified_candidate",
                model_status="rejected_exploration",
                confidence=0.3,
            ),
            settings(
                unified_candidate_demo_direct_enabled=True,
                unified_candidate_demo_execution_enabled=True,
            ),
            10,
            risk_snapshot(actualIsDemo=True),
        )
        allowed = common_execution_gate(
            plan(
                strategy="unified_candidate",
                model_status="rejected_exploration",
                confidence=0.3,
            ),
            settings(
                unified_candidate_demo_direct_enabled=True,
                unified_candidate_demo_execution_enabled=True,
                unified_candidate_demo_allow_rejected_exploration=True,
            ),
            10,
            risk_snapshot(actualIsDemo=True),
        )

        self.assertIn("MODEL_NOT_APPROVED", blocked)
        self.assertIn(
            "UNIFIED_CANDIDATE_REJECTED_EXECUTION_FORBIDDEN",
            blocked,
        )
        self.assertIn("MODEL_NOT_APPROVED", allowed)
        self.assertIn(
            "UNIFIED_CANDIDATE_REJECTED_EXECUTION_FORBIDDEN",
            allowed,
        )

    def test_rejected_unified_candidate_requires_actual_demo_and_live_off(self) -> None:
        actual_live = common_execution_gate(
            plan(
                strategy="unified_candidate",
                model_status="rejected_exploration",
                confidence=0.3,
            ),
            settings(
                unified_candidate_demo_direct_enabled=True,
                unified_candidate_demo_execution_enabled=True,
                unified_candidate_demo_allow_rejected_exploration=True,
            ),
            10,
            risk_snapshot(actualIsDemo=False),
        )
        configured_live = common_execution_gate(
            plan(
                strategy="unified_candidate",
                model_status="rejected_exploration",
                confidence=0.3,
            ),
            settings(
                unified_candidate_demo_direct_enabled=True,
                unified_candidate_demo_execution_enabled=True,
                unified_candidate_demo_allow_rejected_exploration=True,
                trading_mode="live",
                live_trading_enabled=True,
            ),
            10,
            risk_snapshot(actualIsDemo=True),
        )

        self.assertIn("MODEL_NOT_APPROVED", actual_live)
        self.assertIn(
            "UNIFIED_CANDIDATE_REJECTED_EXECUTION_FORBIDDEN",
            actual_live,
        )
        self.assertIn("MODEL_NOT_APPROVED", configured_live)
        self.assertIn("UNIFIED_CANDIDATE_DEMO_MODE_REQUIRED", configured_live)
        self.assertIn(
            "UNIFIED_CANDIDATE_REQUIRES_LIVE_DISABLED",
            configured_live,
        )

    def test_unified_candidate_magic_collision_fails_closed(self) -> None:
        reasons = common_execution_gate(
            plan(
                strategy="unified_candidate",
                model_status="trained_demo_candidate",
                confidence=0.3,
            ),
            settings(
                unified_candidate_demo_direct_enabled=True,
                unified_candidate_demo_execution_enabled=True,
                unified_candidate_mt5_magic=115001,
            ),
            10,
            risk_snapshot(),
        )
        self.assertIn(
            "UNIFIED_CANDIDATE_MAGIC_MUST_DIFFER_FROM_BOT_MAGIC",
            reasons,
        )

    def test_unified_candidate_can_never_execute_in_live_mode(self) -> None:
        reasons = common_execution_gate(
            plan(strategy="unified_candidate", model_status="trained_demo_candidate", confidence=0.3),
            settings(
                unified_candidate_demo_direct_enabled=True,
                unified_candidate_demo_execution_enabled=True,
                trading_mode="live",
                live_trading_enabled=True,
            ),
            10,
            risk_snapshot(),
        )
        self.assertIn("UNIFIED_CANDIDATE_DEMO_MODE_REQUIRED", reasons)
        self.assertIn("UNIFIED_CANDIDATE_REQUIRES_LIVE_DISABLED", reasons)

    def test_missing_risk_snapshot_fails_closed(self) -> None:
        reasons = common_execution_gate(
            plan(),
            settings(),
            10,
            None,
        )
        self.assertIn("RISK_SNAPSHOT_UNAVAILABLE", reasons)

    def test_volume_is_rounded_down_to_broker_step(self) -> None:
        self.assertEqual(_normalize_volume(0.019, 0.01, 1.0, 0.01), 0.01)
        self.assertEqual(_normalize_volume(0.009, 0.01, 1.0, 0.01), 0.0)

    def test_effective_risk_reward_is_direction_aware(self) -> None:
        self.assertAlmostEqual(_effective_risk_reward("buy", 100, 99, 102), 2.0)
        self.assertAlmostEqual(_effective_risk_reward("sell", 100, 101, 98), 2.0)
        self.assertIsNone(_effective_risk_reward("buy", 100, 101, 102))

    def test_worst_case_fill_and_price_rounding_cannot_hide_sub_two_rr(self) -> None:
        worst_buy = _worst_case_entry("buy", 100, 0.01, 10)
        self.assertAlmostEqual(worst_buy, 100.1)
        self.assertIn(
            "EFFECTIVE_RISK_REWARD_BELOW_MINIMUM",
            _risk_reward_reasons("buy", worst_buy, 99, 102, 2.0),
        )
        outward = _round_target_away_from_entry("buy", 102.001, 0.01, 2)
        self.assertEqual(outward, 102.01)

    def test_mt5_comment_is_bounded_but_keeps_fast_scalp_prefix(self) -> None:
        comment = _mt5_comment("fast-scalp fscalp_79900bee-b62b-4b8a-a6e6-915052c7f9e4")
        self.assertLessEqual(len(comment), 20)
        self.assertTrue(comment.startswith("fast-scalp"))

    def test_closed_position_outcome_includes_all_costs_and_exit_price(self) -> None:
        deals = [
            SimpleNamespace(entry=0, profit=0.0, commission=-0.01, swap=0.0, fee=0.0, price=100.0, volume=0.01),
            SimpleNamespace(entry=1, profit=0.20, commission=-0.01, swap=-0.01, fee=0.0, price=100.2, volume=0.01, reason=4),
        ]
        outcome = _closed_position_outcome(deals, {1, 2, 3})
        self.assertIsNotNone(outcome)
        assert outcome is not None
        self.assertAlmostEqual(outcome["realized_pnl"], 0.17)
        self.assertAlmostEqual(outcome["exit_price"], 100.2)
        self.assertEqual(outcome["exit_deal_count"], 1)
        self.assertEqual(outcome["exit_reason_codes"], [4])
        self.assertEqual(outcome["last_exit_reason_code"], 4)
        self.assertNotIn("exit_time_msc", outcome)
        self.assertNotIn("exit_time", outcome)

    def test_closed_position_outcome_uses_latest_deal_clock_and_normalizes_utc(self) -> None:
        utc_exit_msc = 1_704_067_200_123
        broker_offset_seconds = 10_800
        latest = SimpleNamespace(
            ticket=41,
            entry=1,
            profit=0.20,
            commission=0.0,
            swap=0.0,
            fee=0.0,
            price=100.2,
            volume=0.01,
            reason=5,
            time_msc=utc_exit_msc + broker_offset_seconds * 1_000,
        )
        # History ordering is deliberately reversed; the immutable deal clock,
        # not array position, defines the actual broker exit.
        older = SimpleNamespace(
            ticket=99,
            entry=1,
            profit=0.10,
            commission=0.0,
            swap=0.0,
            fee=0.0,
            price=100.1,
            volume=0.01,
            reason=4,
            time_msc=latest.time_msc - 60_000,
        )
        outcome = _closed_position_outcome(
            [latest, older],
            {1, 2, 3},
            broker_offset_seconds,
        )

        self.assertIsNotNone(outcome)
        assert outcome is not None
        self.assertEqual(outcome["exit_time_msc"], utc_exit_msc)
        self.assertEqual(outcome["exit_time"], 1_704_067_200)
        self.assertEqual(outcome["last_exit_reason_code"], 5)

    def test_mt5_calls_are_serialized_across_worker_threads(self) -> None:
        class Probe:
            def __init__(self) -> None:
                self._lock = RLock()
                self.active = 0
                self.maximum = 0

            @_serialized_mt5_call
            def call(self) -> None:
                self.active += 1
                self.maximum = max(self.maximum, self.active)
                time.sleep(0.005)
                self.active -= 1

        probe = Probe()
        with ThreadPoolExecutor(max_workers=4) as executor:
            list(executor.map(lambda _: probe.call(), range(8)))
        self.assertEqual(probe.maximum, 1)


if __name__ == "__main__":
    unittest.main()
