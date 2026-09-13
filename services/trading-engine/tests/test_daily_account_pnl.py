import json
import unittest
from datetime import date, datetime, timezone
from types import SimpleNamespace
from unittest.mock import patch

from app.mt5_client import Mt5Client


def epoch_msc(value: str) -> int:
    return int(datetime.fromisoformat(value).replace(tzinfo=timezone.utc).timestamp() * 1_000)


def deal(
    ticket: int,
    position_id: int,
    entry: int,
    wall_clock: str,
    *,
    symbol: str = "EURUSD",
    magic: int = 0,
    profit: float = 0.0,
    commission: float = 0.0,
    swap: float = 0.0,
    fee: float = 0.0,
    volume: float = 0.1,
):
    return SimpleNamespace(
        ticket=ticket,
        position_id=position_id,
        entry=entry,
        time_msc=epoch_msc(wall_clock),
        symbol=symbol,
        magic=magic,
        profit=profit,
        commission=commission,
        swap=swap,
        fee=fee,
        volume=volume,
    )


def settings():
    return SimpleNamespace(
        mt5_server_time_offset_seconds=None,
        mt5_server_time_offset_fallback_seconds=10_800,
        mt5_server_time_schedule="us_dst_eet",
        mt5_magic=115001,
        unified_candidate_mt5_magic=115101,
        demo_smoke_test_magic=9115001,
    )


class FakeMt5:
    ACCOUNT_TRADE_MODE_DEMO = 0
    ACCOUNT_TRADE_MODE_REAL = 2
    DEAL_ENTRY_IN = 0
    DEAL_ENTRY_OUT = 1
    DEAL_ENTRY_INOUT = 2
    DEAL_ENTRY_OUT_BY = 3

    def __init__(self, login: int = 123456):
        self.account = SimpleNamespace(
            login=login,
            currency="USD",
            trade_mode=self.ACCOUNT_TRADE_MODE_DEMO,
            balance=10_107.15,
            equity=10_108.15,
            profit=1.0,
        )
        prior_entry = deal(
            1,
            10,
            self.DEAL_ENTRY_IN,
            "2026-03-07T12:00:00",
            magic=115001,
            commission=-0.5,
        )
        managed_exit = deal(
            2,
            10,
            self.DEAL_ENTRY_OUT,
            "2026-03-08T10:00:00",
            # The exit magic is deliberately different: ownership must come
            # from the immutable entry deal.
            magic=777,
            profit=10.0,
            commission=-0.5,
        )
        candidate_entry = deal(
            3,
            20,
            self.DEAL_ENTRY_IN,
            "2026-03-08T12:00:00",
            symbol="XAUUSD",
            magic=115101,
            commission=-0.25,
            volume=0.2,
        )
        candidate_partial_exit = deal(
            4,
            20,
            self.DEAL_ENTRY_OUT,
            "2026-03-08T13:00:00",
            symbol="XAUUSD",
            magic=115101,
            profit=2.0,
            commission=-0.1,
            volume=0.05,
        )
        manual_entry = deal(
            5,
            31,
            self.DEAL_ENTRY_IN,
            "2026-03-08T14:00:00",
            symbol="GBPUSD",
            commission=-0.1,
            volume=0.2,
        )
        manual_exit = deal(
            6,
            31,
            self.DEAL_ENTRY_OUT,
            "2026-03-08T15:00:00",
            symbol="GBPUSD",
            profit=-3.8,
            commission=-0.1,
            volume=0.2,
        )
        deposit = deal(
            7,
            0,
            -1,
            "2026-03-08T16:00:00",
            symbol="",
            profit=1_000.0,
            volume=0.0,
        )
        # MT5 ranges may include their right boundary. This deal belongs to
        # the next broker day and must be removed by the final half-open test.
        exact_end = deal(
            8,
            99,
            self.DEAL_ENTRY_OUT,
            "2026-03-09T00:00:00",
            profit=50.0,
        )
        self.range_deals = (
            prior_entry,
            managed_exit,
            candidate_entry,
            candidate_partial_exit,
            manual_entry,
            manual_exit,
            deposit,
            exact_end,
        )
        self.position_history = {
            10: (prior_entry, managed_exit),
            20: (candidate_entry, candidate_partial_exit),
            31: (manual_entry, manual_exit),
            99: (exact_end,),
        }
        self.range_calls = 0

    def account_info(self):
        return self.account

    def history_deals_get(self, *args, **kwargs):
        if "position" in kwargs:
            return self.position_history.get(int(kwargs["position"]), ())
        self.range_calls += 1
        return self.range_deals

    def positions_get(self):
        return (SimpleNamespace(identifier=20, ticket=20),)


class DailyAccountPnlTests(unittest.TestCase):
    def report(self, fake: FakeMt5, account_day: date):
        client = Mt5Client(settings())
        client.connect = lambda: (True, None)
        with patch("app.mt5_client.mt5", fake):
            return client.daily_account_pnl(account_day)

    def test_completed_broker_day_is_authoritative_bounded_and_private(self):
        fake = FakeMt5()
        report = self.report(fake, date(2026, 3, 8))

        self.assertTrue(report["available"])
        self.assertEqual(report["source"], "mt5_immutable_deal_history")
        self.assertEqual(report["accountDay"]["key"], "2026-03-08")
        self.assertEqual(report["accountDay"]["startUtc"], "2026-03-07T22:00:00Z")
        self.assertEqual(report["accountDay"]["endUtcExclusive"], "2026-03-08T21:00:00Z")
        self.assertEqual(report["accountDay"]["durationHours"], 23.0)
        self.assertAlmostEqual(report["pnl"]["grossProfit"], 8.2)
        self.assertAlmostEqual(report["pnl"]["commission"], -1.05)
        self.assertAlmostEqual(report["pnl"]["netTradingPnl"], 7.15)
        self.assertEqual(report["activity"]["dealCount"], 5)
        self.assertEqual(report["metrics"]["closedPositions"], 2)
        self.assertEqual(report["metrics"]["wins"], 1)
        self.assertEqual(report["metrics"]["losses"], 1)
        self.assertAlmostEqual(report["metrics"]["profitFactor"], 2.25)
        self.assertIsNone(report["metrics"]["averageR"])
        self.assertAlmostEqual(report["metrics"]["best"]["netPnl"], 9.0)
        self.assertAlmostEqual(report["metrics"]["worst"]["netPnl"], -4.0)
        self.assertEqual(report["metrics"]["best"]["attribution"], "managed_application")
        self.assertAlmostEqual(report["curve"][-1]["cumulativeNetPnl"], 7.15)
        self.assertEqual(report["nonTradingCashFlow"], {
            "dealCount": 1,
            "netAmount": 1_000.0,
            "excludedFromPnl": True,
        })
        owners = {row["owner"]: row for row in report["attribution"]}
        self.assertAlmostEqual(owners["managed_application"]["netTradingPnl"], 9.5)
        self.assertAlmostEqual(owners["managed_unified_candidate"]["netTradingPnl"], 1.65)
        self.assertAlmostEqual(owners["manual_or_external"]["netTradingPnl"], -4.0)
        serialized = json.dumps(report).lower()
        self.assertNotIn('"login"', serialized)
        self.assertNotIn('"ticket"', serialized)
        self.assertTrue(report["integrity"]["noMongoTradeReconstruction"])

    def test_fall_transition_broker_day_is_25_hours(self):
        report = self.report(FakeMt5(), date(2026, 11, 1))
        # The current test clock is before this day, so publication is
        # correctly blocked even though its exact broker window is exposed.
        self.assertFalse(report["available"])
        self.assertEqual(report["reason"], "ACCOUNT_DAY_NOT_COMPLETE")
        self.assertEqual(report["accountDay"]["startUtc"], "2026-10-31T21:00:00Z")
        self.assertEqual(report["accountDay"]["endUtcExclusive"], "2026-11-01T22:00:00Z")
        self.assertEqual(report["accountDay"]["durationHours"], 25.0)

    def test_current_or_future_day_fails_before_history_is_read(self):
        fake = FakeMt5()
        report = self.report(fake, date(2099, 1, 1))
        self.assertFalse(report["available"])
        self.assertEqual(report["reason"], "ACCOUNT_DAY_NOT_COMPLETE")
        self.assertEqual(fake.range_calls, 0)

    def test_account_switch_changes_only_the_non_sensitive_account_marker(self):
        first = self.report(FakeMt5(login=123456), date(2026, 3, 8))
        second = self.report(FakeMt5(login=654321), date(2026, 3, 8))
        self.assertNotEqual(
            first["account"]["accountKey"],
            second["account"]["accountKey"],
        )
        self.assertEqual(len(first["account"]["accountKey"]), 24)

    def test_real_deal_curve_is_deterministically_bounded_and_keeps_final_pnl(self):
        fake = FakeMt5()
        many = tuple(
            deal(
                10_000 + index,
                20,
                fake.DEAL_ENTRY_IN,
                f"2026-03-08T01:{index // 60:02d}:{index % 60:02d}",
                symbol="XAUUSD",
                magic=115101,
                commission=-0.01,
                volume=0.01,
            )
            for index in range(600)
        )
        fake.range_deals = many
        fake.position_history = {20: many}
        report = self.report(fake, date(2026, 3, 8))

        self.assertEqual(report["integrity"]["curveSourcePointCount"], 600)
        self.assertEqual(report["integrity"]["curvePointCount"], 500)
        self.assertTrue(report["integrity"]["curveTruncated"])
        self.assertEqual(len(report["curve"]), 500)
        self.assertAlmostEqual(report["curve"][-1]["cumulativeNetPnl"], -6.0)


if __name__ == "__main__":
    unittest.main()
