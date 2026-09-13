import unittest

from app.config import Settings
from app.runtime_settings import apply_runtime_settings
from app.schemas import RuntimeSettingsRequest
import app.runtime_settings as runtime_settings


class FakeClient:
    def __init__(self, mode="demo", available=True) -> None:
        self.mode = mode
        self.available = available

    def account(self):
        return {"available": self.available, "trade_mode": self.mode}


class RuntimeSettingsTests(unittest.TestCase):
    def setUp(self) -> None:
        runtime_settings._revision = 0
        runtime_settings._updated_at = None

    def test_empty_real_account_placeholder_is_unset(self) -> None:
        configuration = Settings(_env_file=None, mt5_real_login="")
        self.assertIsNone(configuration.mt5_real_login)

    def test_live_mode_selects_isolated_real_credentials_when_provided(self) -> None:
        configuration = Settings(
            _env_file=None,
            trading_mode="live",
            mt5_login=111,
            mt5_password="demo-password",
            mt5_server="demo-server",
            mt5_real_login=222,
            mt5_real_password="real-password",
            mt5_real_server="real-server",
        )
        self.assertEqual(configuration.mt5_login, 222)
        self.assertEqual(configuration.mt5_password, "real-password")
        self.assertEqual(configuration.mt5_server, "real-server")

    def test_dow_jones_has_index_specific_spread_limits(self) -> None:
        configuration = Settings(_env_file=None)
        self.assertIn("DJIUSD", configuration.allowed_symbols)
        self.assertEqual(configuration.max_spread_for("DJIUSD"), 800)
        self.assertEqual(
            configuration.max_spread_for("DJIUSD", "unified_candidate"),
            600,
        )

    def test_applies_allowlisted_demo_limits_after_actual_account_check(self) -> None:
        settings = Settings(_env_file=None, trading_mode="demo", live_trading_enabled=False)
        result = apply_runtime_settings(settings, FakeClient(), RuntimeSettingsRequest(
            revision=1,
            values={
                "demoUnrestrictedExecutionEnabled": True,
                "rlDemoMaxDailyDrawdown": 0.04,
                "rlDemoMaxConsecutiveLosses": 4,
                "unifiedCandidateDemoExecutionEnabled": True,
                "unifiedCandidateDemoAllowRejectedExploration": True,
                "unifiedCandidateDemoMinTradeConfidence": 0.31,
                "unifiedCandidateDemoMaxTradesPerDay": 240,
                "unifiedCandidateDemoMaxOpenPositions": 8,
                "unifiedCandidateDemoMaxConsecutiveLosses": 17,
                "unifiedCandidateDemoLossStreakCooldownMinutes": 45,
                "unifiedCandidateDemoMaxDailyDrawdown": 0.12,
                "unifiedCandidateDemoMaxTotalDrawdown": 0.24,
            },
        ))
        self.assertEqual(result["revision"], 1)
        self.assertTrue(settings.demo_unrestricted_active)
        self.assertEqual(settings.rl_demo_max_daily_drawdown, 0.04)
        self.assertEqual(settings.rl_demo_max_consecutive_losses, 4)
        self.assertTrue(settings.unified_candidate_demo_execution_enabled)
        self.assertTrue(settings.unified_candidate_demo_allow_rejected_exploration)
        self.assertEqual(settings.unified_candidate_demo_min_trade_confidence, 0.31)
        self.assertEqual(settings.unified_candidate_demo_max_trades_per_day, 240)
        self.assertEqual(settings.unified_candidate_demo_max_open_positions, 8)
        self.assertEqual(settings.unified_candidate_demo_max_consecutive_losses, 17)
        self.assertEqual(settings.unified_candidate_demo_loss_streak_cooldown_minutes, 45)
        self.assertEqual(settings.unified_candidate_demo_max_daily_drawdown, 0.12)
        self.assertEqual(settings.unified_candidate_demo_max_total_drawdown, 0.24)

    def test_rejects_unknown_stale_and_non_demo_changes(self) -> None:
        settings = Settings(_env_file=None, trading_mode="demo", live_trading_enabled=False)
        with self.assertRaisesRegex(ValueError, "RUNTIME_SETTING_NOT_ALLOWED"):
            apply_runtime_settings(settings, FakeClient(), RuntimeSettingsRequest(revision=1, values={"liveTradingEnabled": True}))
        with self.assertRaisesRegex(ValueError, "DEMO_SETTINGS_REQUIRE_ACTUAL_DEMO_ACCOUNT"):
            apply_runtime_settings(settings, FakeClient(mode="live"), RuntimeSettingsRequest(revision=1, values={"rlDemoExecutionEnabled": True}))
        apply_runtime_settings(settings, FakeClient(), RuntimeSettingsRequest(revision=2, values={"maxDailyDrawdown": 0.03}))
        with self.assertRaisesRegex(ValueError, "RUNTIME_SETTINGS_REVISION_STALE"):
            apply_runtime_settings(settings, FakeClient(), RuntimeSettingsRequest(revision=1, values={"maxDailyDrawdown": 0.02}))


if __name__ == "__main__":
    unittest.main()
