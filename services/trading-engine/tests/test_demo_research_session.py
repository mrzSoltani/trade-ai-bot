import sqlite3
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from app.execution_guard import ExecutionLedger
from app.mt5_client import Mt5Client


def settings(path: Path, **overrides):
    values = {
        "execution_ledger_path": path,
        "mt5_magic": 115001,
        "unified_candidate_mt5_magic": 115101,
        "mt5_server_time_offset_seconds": 0,
        "trading_mode": "demo",
        "live_trading_enabled": False,
        "unified_candidate_demo_loss_streak_cooldown_minutes": 360,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def candidate_deals(now_msc: int):
    return (
        SimpleNamespace(
            position_id=1,
            magic=115101,
            entry=0,
            profit=0.0,
            time_msc=now_msc - 122_000,
        ),
        SimpleNamespace(
            position_id=1,
            magic=115101,
            entry=1,
            profit=-2.0,
            time_msc=now_msc - 120_000,
        ),
        SimpleNamespace(
            position_id=2,
            magic=115101,
            entry=0,
            profit=0.0,
            time_msc=now_msc - 12_000,
        ),
        SimpleNamespace(
            position_id=2,
            magic=115101,
            entry=1,
            profit=-1.0,
            time_msc=now_msc - 10_000,
        ),
    )


def fake_mt5(deals, positions=(), trade_mode=0):
    return SimpleNamespace(
        ACCOUNT_TRADE_MODE_DEMO=0,
        ACCOUNT_TRADE_MODE_REAL=2,
        DEAL_ENTRY_IN=0,
        DEAL_ENTRY_OUT=1,
        DEAL_ENTRY_INOUT=2,
        DEAL_ENTRY_OUT_BY=3,
        account_info=lambda: SimpleNamespace(
            balance=97.0,
            equity=97.0,
            trade_mode=trade_mode,
            margin=0.0,
            margin_free=97.0,
            margin_level=0.0,
        ),
        history_deals_get=lambda *_args: deals,
        positions_get=lambda: positions,
    )


class DemoResearchSessionTests(unittest.TestCase):
    def test_epoch_ledger_is_persistent_append_only_and_tamper_evident(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "execution.sqlite3"
            ledger = ExecutionLedger(path)
            first = ledger.start_research_session_epoch(
                "unified_candidate:115101",
                100.0,
                {"rawTradesToday": 7},
                action="demo_session_reset",
                started_at=1_700_000_000.0,
            )
            second = ledger.start_research_session_epoch(
                "unified_candidate:115101",
                99.0,
                {"rawTradesToday": 9},
                action="demo_session_reset",
                started_at=1_700_000_100.0,
            )
            self.assertEqual(first["previousHash"], "GENESIS")
            self.assertEqual(second["previousHash"], first["auditHead"])
            self.assertTrue(second["chainValid"])
            ledger.close()

            reopened = ExecutionLedger(path)
            latest = reopened.latest_research_session_epoch(
                "unified_candidate:115101"
            )
            self.assertEqual(latest["epochId"], second["epochId"])
            self.assertTrue(latest["persisted"])
            self.assertTrue(latest["chainValid"])
            reopened.close()

            connection = sqlite3.connect(path)
            connection.execute(
                "UPDATE research_session_epochs SET evidence_json = ? "
                "WHERE sequence = 1",
                ('{"tampered":true}',),
            )
            connection.commit()
            connection.close()
            verifier = ExecutionLedger(path)
            self.assertFalse(
                verifier.research_session_chain_valid(
                    "unified_candidate:115101"
                )
            )
            with self.assertRaisesRegex(
                RuntimeError,
                "RESEARCH_SESSION_AUDIT_CHAIN_INVALID",
            ):
                verifier.start_research_session_epoch(
                    "unified_candidate:115101",
                    98.0,
                    {"rawTradesToday": 10},
                    action="demo_session_reset",
                    started_at=1_700_000_200.0,
                )
            verifier.close()

    def test_candidate_epoch_resets_only_effective_quota_and_streak(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "execution.sqlite3"
            now_msc = int(datetime.now(timezone.utc).timestamp() * 1_000)
            deals = candidate_deals(now_msc)
            broker = fake_mt5(deals)
            client = Mt5Client(settings(path))
            client.connect = lambda: (True, None)

            with patch("app.mt5_client.mt5", broker):
                before = client.risk_snapshot("unified_candidate")
                result = client.reset_demo_research_session(
                    "demo_session_reset"
                )
                after = client.risk_snapshot("unified_candidate")

            self.assertEqual(before["tradesToday"], 2)
            self.assertEqual(before["consecutiveLosses"], 2)
            self.assertAlmostEqual(before["dailyDrawdown"], 0.03)
            self.assertAlmostEqual(before["totalDrawdown"], 0.03)

            self.assertEqual(result["effectiveTradesTodayBeforeReset"], 2)
            self.assertEqual(result["effectiveTradesTodayAfterReset"], 0)
            self.assertEqual(
                result["effectiveConsecutiveLossesBeforeReset"],
                2,
            )
            self.assertEqual(
                result["effectiveConsecutiveLossesAfterReset"],
                0,
            )
            self.assertTrue(result["rawBrokerHistoryPreserved"])
            self.assertTrue(result["drawdownEvidencePreserved"])
            self.assertFalse(result["dailyDrawdownReset"])
            self.assertFalse(result["totalDrawdownReset"])
            self.assertTrue(result["hardRiskGatesPreserved"])
            self.assertTrue(result["sessionEpoch"]["persisted"])
            self.assertTrue(result["sessionEpoch"]["chainValid"])

            self.assertEqual(after["tradesToday"], 0)
            self.assertEqual(after["effectiveTradesToday"], 0)
            self.assertEqual(after["consecutiveLosses"], 0)
            self.assertEqual(after["effectiveConsecutiveLosses"], 0)
            self.assertEqual(after["rawTradesToday"], 2)
            self.assertEqual(after["rawConsecutiveLosses"], 2)
            self.assertAlmostEqual(after["dailyDrawdown"], 0.03)
            self.assertAlmostEqual(after["rawDailyDrawdown"], 0.03)
            self.assertAlmostEqual(after["totalDrawdown"], 0.03)
            self.assertAlmostEqual(after["rawTotalDrawdown"], 0.03)
            self.assertTrue(after["researchSession"]["active"])
            self.assertTrue(
                after["researchSession"]["drawdownEvidencePreserved"]
            )

            client._ledger().close()
            restarted = Mt5Client(settings(path))
            restarted.connect = lambda: (True, None)
            with patch("app.mt5_client.mt5", broker):
                persisted = restarted.risk_snapshot("unified_candidate")
            self.assertEqual(persisted["tradesToday"], 0)
            self.assertEqual(persisted["consecutiveLosses"], 0)
            self.assertEqual(
                persisted["researchSession"]["epochId"],
                result["sessionEpoch"]["epochId"],
            )
            self.assertTrue(persisted["researchSession"]["chainValid"])
            restarted._ledger().close()

    def test_reset_boundary_requires_demo_live_off_and_no_positions(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "execution.sqlite3"
            now_msc = int(datetime.now(timezone.utc).timestamp() * 1_000)
            deals = candidate_deals(now_msc)
            cases = (
                (
                    settings(path, trading_mode="live"),
                    fake_mt5(deals),
                    "SAFE_DEMO_RESET_CONFIGURED_DEMO_MODE_REQUIRED",
                ),
                (
                    settings(path, live_trading_enabled=True),
                    fake_mt5(deals),
                    "SAFE_DEMO_RESET_REQUIRES_LIVE_DISABLED",
                ),
                (
                    settings(path),
                    fake_mt5(deals, trade_mode=2),
                    "SAFE_DEMO_RESET_ACTUAL_MT5_DEMO_REQUIRED",
                ),
                (
                    settings(path),
                    fake_mt5(deals, positions=(SimpleNamespace(ticket=1),)),
                    "SAFE_DEMO_RESET_REQUIRES_NO_OPEN_POSITIONS:1",
                ),
            )
            for config, broker, reason in cases:
                with self.subTest(reason=reason):
                    client = Mt5Client(config)
                    client.connect = lambda: (True, None)
                    with patch("app.mt5_client.mt5", broker):
                        with self.assertRaisesRegex(
                            (ValueError, RuntimeError),
                            reason,
                        ):
                            client.reset_demo_research_session(
                                "demo_session_reset"
                            )


if __name__ == "__main__":
    unittest.main()
