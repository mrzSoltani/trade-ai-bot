import unittest
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import patch

from app.mt5_client import Mt5Client


def settings(**overrides):
    values = {
        "mt5_server_time_offset_seconds": None,
        "allowed_symbols": {"EURUSD"},
    }
    values.update(overrides)
    return SimpleNamespace(**values)


class BrokerTimeTests(unittest.TestCase):
    def test_candle_start_pos_is_an_offset_from_the_requested_bar_domain(self):
        calls = []
        fake_mt5 = SimpleNamespace(
            TIMEFRAME_M15=15,
            copy_rates_from_pos=lambda *args: calls.append(args) or [],
        )
        client = Mt5Client(settings(mt5_server_time_offset_seconds=0))
        client.connect = lambda: (True, None)
        client._resolve_symbol = lambda _symbol: (SimpleNamespace(), "EURUSD!")

        with patch("app.mt5_client.mt5", fake_mt5):
            client.candles("EURUSD", "M15", 100, start_pos=2_000)
            client.candles(
                "EURUSD",
                "M15",
                100,
                include_current=True,
                start_pos=2_000,
            )

        # Closed-bar mode always skips position zero (the forming candle), so
        # an offset of 2,000 starts at MT5 position 2,001. Explicit current-bar
        # mode retains MT5's native position domain.
        self.assertEqual(calls[0], ("EURUSD!", 15, 2_001, 100))
        self.assertEqual(calls[1], ("EURUSD!", 15, 2_000, 100))

    def test_candle_start_pos_rejects_negative_offsets(self):
        client = Mt5Client(settings(mt5_server_time_offset_seconds=0))
        with self.assertRaisesRegex(ValueError, "START_POS_MUST_BE_NONNEGATIVE"):
            client.candles("EURUSD", "M15", 100, start_pos=-1)

    def test_infers_live_half_hour_server_offset(self):
        self.assertEqual(
            Mt5Client._infer_server_time_offset_seconds(110_799, 100_000),
            10_800,
        )

    def test_rejects_offset_outside_timezone_bounds(self):
        self.assertIsNone(
            Mt5Client._infer_server_time_offset_seconds(100_000, 300_000)
        )

    def test_us_dst_eet_schedule_uses_winter_and_summer_offsets(self):
        winter = datetime(2025, 12, 15, tzinfo=timezone.utc).timestamp()
        summer = datetime(2026, 7, 15, tzinfo=timezone.utc).timestamp()
        before_transition = datetime(
            2026, 3, 7, 23, 59, tzinfo=timezone.utc
        ).timestamp()
        after_transition = datetime(
            2026, 3, 8, 0, 0, tzinfo=timezone.utc
        ).timestamp()

        self.assertEqual(
            Mt5Client._us_dst_eet_offset_seconds(winter),
            7_200,
        )
        self.assertEqual(
            Mt5Client._us_dst_eet_offset_seconds(summer),
            10_800,
        )
        self.assertEqual(
            Mt5Client._us_dst_eet_offset_seconds(before_transition),
            7_200,
        )
        self.assertEqual(
            Mt5Client._us_dst_eet_offset_seconds(after_transition),
            10_800,
        )

    def test_live_advancing_clock_confirms_and_applies_inferred_offset(self):
        client = Mt5Client(settings())
        ticks = [
            SimpleNamespace(time=110_800, time_msc=110_800_000),
            SimpleNamespace(time=110_801, time_msc=110_801_000),
            SimpleNamespace(time=110_802, time_msc=110_802_000),
        ]

        with (
            patch(
                "app.mt5_client.time.time",
                side_effect=[100_000, 100_001, 100_002],
            ),
            patch("app.mt5_client.log_event"),
        ):
            offsets = [
                client._broker_time_offset_seconds("EURUSD", tick)
                for tick in ticks
            ]

        self.assertEqual(offsets, [0, 0, 10_800])
        self.assertEqual(client._detected_server_time_offset_seconds, 10_800)

    def test_frozen_half_hour_aligned_quote_never_creates_offset(self):
        client = Mt5Client(settings())
        frozen = SimpleNamespace(time=110_800, time_msc=110_800_000)

        # Every local timestamp makes the same old quote look like another
        # exact half-hour timezone candidate.  With no broker-clock progress,
        # none of those candidates is valid evidence.
        with patch(
            "app.mt5_client.time.time",
            side_effect=[100_000, 101_800, 103_600, 105_400],
        ):
            offsets = [
                client._broker_time_offset_seconds("EURUSD", frozen)
                for _ in range(4)
            ]

        self.assertEqual(offsets, [0, 0, 0, 0])
        self.assertIsNone(client._detected_server_time_offset_seconds)

    def test_frozen_market_preserves_last_confirmed_wall_clock_offset(self):
        client = Mt5Client(settings())
        live_ticks = [
            SimpleNamespace(time=110_800, time_msc=110_800_000),
            SimpleNamespace(time=110_801, time_msc=110_801_000),
            SimpleNamespace(time=110_802, time_msc=110_802_000),
        ]
        with (
            patch(
                "app.mt5_client.time.time",
                side_effect=[100_000, 100_001, 100_002],
            ),
            patch("app.mt5_client.log_event"),
        ):
            for tick in live_ticks:
                client._broker_time_offset_seconds("EURUSD", tick)

        frozen = live_ticks[-1]
        with patch(
            "app.mt5_client.time.time",
            side_effect=[101_802, 103_602, 105_402],
        ):
            offsets = [
                client._broker_time_offset_seconds("EURUSD", frozen)
                for _ in range(3)
            ]

        self.assertEqual(offsets, [10_800, 10_800, 10_800])
        self.assertEqual(client._detected_server_time_offset_seconds, 10_800)

    def test_fallback_offset_is_used_until_live_evidence_is_confirmed(self):
        client = Mt5Client(
            settings(mt5_server_time_offset_fallback_seconds=10_800)
        )
        frozen = SimpleNamespace(time=110_800, time_msc=110_800_000)
        with patch("app.mt5_client.time.time", return_value=200_000):
            self.assertEqual(
                client._broker_time_offset_seconds("EURUSD", frozen),
                10_800,
            )

        live_ticks = [
            SimpleNamespace(time=107_200, time_msc=107_200_000),
            SimpleNamespace(time=107_201, time_msc=107_201_000),
            SimpleNamespace(time=107_202, time_msc=107_202_000),
        ]
        with (
            patch(
                "app.mt5_client.time.time",
                side_effect=[100_000, 100_001, 100_002],
            ),
            patch("app.mt5_client.log_event"),
        ):
            offsets = [
                client._broker_time_offset_seconds("EURUSD", tick)
                for tick in live_ticks
            ]
        self.assertEqual(offsets, [10_800, 10_800, 7_200])

    def test_slow_stale_clock_progress_does_not_confirm_offset(self):
        client = Mt5Client(settings())
        ticks = [
            SimpleNamespace(time=110_800, time_msc=110_800_000),
            SimpleNamespace(time=110_801, time_msc=110_801_000),
            SimpleNamespace(time=110_802, time_msc=110_802_000),
        ]
        with patch(
            "app.mt5_client.time.time",
            side_effect=[100_000, 100_060, 100_120],
        ):
            offsets = [
                client._broker_time_offset_seconds("EURUSD", tick)
                for tick in ticks
            ]

        self.assertEqual(offsets, [0, 0, 0])
        self.assertIsNone(client._detected_server_time_offset_seconds)

    def test_position_timestamp_is_normalized_from_broker_clock(self):
        client = Mt5Client(settings(mt5_server_time_offset_seconds=10_800))
        position = SimpleNamespace(
            ticket=1,
            identifier=1,
            symbol="EURUSD!",
            volume=0.01,
            price_open=1.1,
            price_current=1.1,
            sl=1.0,
            tp=1.2,
            profit=0.0,
            magic=115001,
            type=0,
            comment="fast-scalp test",
            time=110_800,
            time_msc=110_800_250,
        )
        payload = client._position_dict(position)
        self.assertEqual(payload["time"], 100_000)
        self.assertEqual(payload["time_msc"], 100_000_250)
        self.assertEqual(payload["broker_time_offset_seconds"], 10_800)

    def test_current_fast_scalp_bar_normalizes_broker_epoch(self):
        local_minute = 1_000_020
        offset = 10_800
        server_minute = local_minute + offset
        rates = [
            {
                "time": server_minute - ((69 - index) * 60),
                "open": 1.1,
                "high": 1.1002,
                "low": 1.0998,
                "close": 1.1,
                "tick_volume": 10,
                "spread": 10,
            }
            for index in range(70)
        ]
        current_tick = SimpleNamespace(
            time=server_minute + 6,
            time_msc=(server_minute + 6) * 1000,
        )
        fake_mt5 = SimpleNamespace(
            TIMEFRAME_M1=1,
            copy_rates_from_pos=lambda *_args: rates,
            symbol_info_tick=lambda _symbol: current_tick,
        )
        client = Mt5Client(
            settings(mt5_server_time_offset_seconds=offset)
        )
        client.connect = lambda: (True, None)
        client._resolve_symbol = lambda _symbol: (SimpleNamespace(), "EURUSD!")
        client._opening_tick_samples = lambda _symbol, requested, _seconds: {
            server_minute: {
                "first_mid": 1.1,
                "last_mid": 1.1001,
                "high_mid": 1.1001,
                "low_mid": 1.1,
                "mean_spread_price": 0.0001,
                "max_spread_price": 0.0001,
                "tick_count": 3,
                "up_ticks": 1,
                "down_ticks": 0,
            }
        } if server_minute in requested else {}

        with (
            patch("app.mt5_client.mt5", fake_mt5),
            patch("app.mt5_client.time.time", return_value=local_minute + 6),
        ):
            result = client.fast_scalp_data(
                "EURUSD",
                70,
                5,
                include_current=True,
                include_history_opening=False,
            )

        self.assertEqual(result[-1]["timestamp"], local_minute)
        self.assertTrue(result[-1]["opening"]["available"])
        self.assertEqual(result[-1]["opening"]["tickCount"], 3)

    def test_risk_attributes_close_by_position_entry_magic(self):
        smoke_entry = SimpleNamespace(
            position_id=1,
            magic=9115001,
            entry=0,
            profit=0.0,
            time_msc=1,
        )
        diagnostic_close = SimpleNamespace(
            position_id=1,
            magic=115001,
            entry=1,
            profit=-0.13,
            time_msc=2,
        )
        bot_entry = SimpleNamespace(
            position_id=2,
            magic=115001,
            entry=0,
            profit=0.0,
            time_msc=3,
        )
        bot_close = SimpleNamespace(
            position_id=2,
            magic=115001,
            entry=1,
            profit=-0.05,
            time_msc=4,
        )
        deals = (smoke_entry, diagnostic_close, bot_entry, bot_close)
        fake_mt5 = SimpleNamespace(
            DEAL_ENTRY_IN=0,
            DEAL_ENTRY_OUT=1,
            DEAL_ENTRY_INOUT=2,
            DEAL_ENTRY_OUT_BY=3,
            account_info=lambda: SimpleNamespace(balance=99.0, equity=99.0),
            history_deals_get=lambda *_args: deals,
            positions_get=lambda: (),
        )
        client = Mt5Client(
            settings(
                mt5_server_time_offset_seconds=10_800,
                mt5_magic=115001,
            )
        )
        client.connect = lambda: (True, None)
        with patch("app.mt5_client.mt5", fake_mt5):
            snapshot = client.risk_snapshot()

        self.assertEqual(snapshot["tradesToday"], 1)
        self.assertAlmostEqual(snapshot["realizedPnlToday"], -0.05)
        self.assertEqual(snapshot["consecutiveLosses"], 1)

    def test_closed_losses_remain_in_peak_to_equity_drawdown(self):
        deals = (
            SimpleNamespace(position_id=10, magic=115001, entry=0, profit=0.0, time_msc=1),
            SimpleNamespace(position_id=10, magic=115001, entry=1, profit=-10.0, time_msc=2),
            SimpleNamespace(position_id=11, magic=115001, entry=0, profit=0.0, time_msc=3),
            SimpleNamespace(position_id=11, magic=115001, entry=1, profit=-5.0, time_msc=4),
        )
        fake_mt5 = SimpleNamespace(
            DEAL_ENTRY_IN=0,
            DEAL_ENTRY_OUT=1,
            DEAL_ENTRY_INOUT=2,
            DEAL_ENTRY_OUT_BY=3,
            account_info=lambda: SimpleNamespace(balance=85.0, equity=85.0),
            history_deals_get=lambda *_args: deals,
            positions_get=lambda: (),
        )
        client = Mt5Client(settings(mt5_magic=115001))
        client.connect = lambda: (True, None)
        with patch("app.mt5_client.mt5", fake_mt5):
            snapshot = client.risk_snapshot()

        self.assertAlmostEqual(snapshot["peakEquity90d"], 100.0)
        self.assertAlmostEqual(snapshot["totalDrawdown"], 0.15)
        self.assertEqual(snapshot["consecutiveLosses"], 2)

    def test_partial_exit_deals_count_as_one_closed_position_outcome(self):
        deals = (
            SimpleNamespace(position_id=20, magic=115001, entry=0, profit=0.0, time_msc=1),
            SimpleNamespace(position_id=20, magic=115001, entry=1, profit=-4.0, time_msc=2),
            SimpleNamespace(position_id=20, magic=115001, entry=1, profit=-6.0, time_msc=3),
        )
        fake_mt5 = SimpleNamespace(
            DEAL_ENTRY_IN=0,
            DEAL_ENTRY_OUT=1,
            DEAL_ENTRY_INOUT=2,
            DEAL_ENTRY_OUT_BY=3,
            account_info=lambda: SimpleNamespace(balance=90.0, equity=90.0),
            history_deals_get=lambda *_args: deals,
            positions_get=lambda: (),
        )
        client = Mt5Client(settings(mt5_magic=115001))
        client.connect = lambda: (True, None)
        with patch("app.mt5_client.mt5", fake_mt5):
            snapshot = client.risk_snapshot()

        self.assertEqual(snapshot["consecutiveLosses"], 1)
        self.assertAlmostEqual(snapshot["totalDrawdown"], 0.1)

    def test_candidate_snapshot_ignores_generic_history_drawdown(self):
        deals = (
            SimpleNamespace(position_id=30, magic=115001, entry=0, profit=0.0, time_msc=1),
            SimpleNamespace(position_id=30, magic=115001, entry=1, profit=-80.0, time_msc=2),
            SimpleNamespace(position_id=31, magic=115101, entry=0, profit=0.0, time_msc=3),
        )
        fake_mt5 = SimpleNamespace(
            DEAL_ENTRY_IN=0,
            DEAL_ENTRY_OUT=1,
            DEAL_ENTRY_INOUT=2,
            DEAL_ENTRY_OUT_BY=3,
            account_info=lambda: SimpleNamespace(balance=20.0, equity=20.0),
            history_deals_get=lambda *_args: deals,
            positions_get=lambda: (),
        )
        client = Mt5Client(
            settings(mt5_magic=115001, unified_candidate_mt5_magic=115101)
        )
        client.connect = lambda: (True, None)
        with patch("app.mt5_client.mt5", fake_mt5):
            snapshot = client.risk_snapshot("unified_candidate")

        self.assertEqual(snapshot["strategyMagic"], 115101)
        self.assertEqual(snapshot["tradesToday"], 1)
        self.assertEqual(snapshot["consecutiveLosses"], 0)
        self.assertAlmostEqual(snapshot["totalDrawdown"], 0.0)

    def test_candidate_demo_loss_streak_cools_down_without_erasing_raw_telemetry(self):
        now_msc = int(datetime.now(timezone.utc).timestamp() * 1_000)

        def snapshot_for(age_minutes):
            close_msc = now_msc - (age_minutes * 60 * 1_000)
            deals = (
                SimpleNamespace(
                    position_id=40,
                    magic=115101,
                    entry=0,
                    profit=0.0,
                    time_msc=close_msc - 2_000,
                ),
                SimpleNamespace(
                    position_id=40,
                    magic=115101,
                    entry=1,
                    profit=-1.0,
                    time_msc=close_msc - 1_000,
                ),
                SimpleNamespace(
                    position_id=41,
                    magic=115101,
                    entry=0,
                    profit=0.0,
                    time_msc=close_msc,
                ),
                SimpleNamespace(
                    position_id=41,
                    magic=115101,
                    entry=1,
                    profit=-1.0,
                    time_msc=close_msc + 1_000,
                ),
            )
            fake_mt5 = SimpleNamespace(
                ACCOUNT_TRADE_MODE_DEMO=0,
                DEAL_ENTRY_IN=0,
                DEAL_ENTRY_OUT=1,
                DEAL_ENTRY_INOUT=2,
                DEAL_ENTRY_OUT_BY=3,
                account_info=lambda: SimpleNamespace(
                    balance=98.0,
                    equity=98.0,
                    trade_mode=0,
                ),
                history_deals_get=lambda *_args: deals,
                positions_get=lambda: (),
            )
            client = Mt5Client(
                settings(
                    mt5_magic=115001,
                    unified_candidate_mt5_magic=115101,
                    trading_mode="demo",
                    live_trading_enabled=False,
                    unified_candidate_demo_loss_streak_cooldown_minutes=60,
                )
            )
            client.connect = lambda: (True, None)
            with patch("app.mt5_client.mt5", fake_mt5):
                return client.risk_snapshot("unified_candidate")

        cooling = snapshot_for(5)
        cooled = snapshot_for(120)

        self.assertEqual(cooling["consecutiveLosses"], 2)
        self.assertEqual(cooling["rawConsecutiveLosses"], 2)
        self.assertEqual(cooling["effectiveConsecutiveLosses"], 2)
        self.assertFalse(cooling["lossStreakCooldownApplied"])
        self.assertGreater(cooling["lossStreakCooldownRemainingSeconds"], 0)
        self.assertEqual(cooled["consecutiveLosses"], 2)
        self.assertEqual(cooled["rawConsecutiveLosses"], 2)
        self.assertEqual(cooled["effectiveConsecutiveLosses"], 0)
        self.assertTrue(cooled["lossStreakCooldownEligible"])
        self.assertTrue(cooled["lossStreakCooldownApplied"])
        self.assertEqual(cooled["lossStreakCooldownRemainingSeconds"], 0)
        self.assertIsNotNone(cooled["lastClosedLossAt"])

    def test_candidate_loss_streak_cooldown_is_never_applied_to_live(self):
        now_msc = int(datetime.now(timezone.utc).timestamp() * 1_000)
        deals = (
            SimpleNamespace(
                position_id=50,
                magic=115101,
                entry=0,
                profit=0.0,
                time_msc=now_msc - (3 * 60 * 60 * 1_000),
            ),
            SimpleNamespace(
                position_id=50,
                magic=115101,
                entry=1,
                profit=-1.0,
                time_msc=now_msc - (3 * 60 * 60 * 1_000) + 1_000,
            ),
        )
        fake_mt5 = SimpleNamespace(
            ACCOUNT_TRADE_MODE_DEMO=0,
            ACCOUNT_TRADE_MODE_REAL=2,
            DEAL_ENTRY_IN=0,
            DEAL_ENTRY_OUT=1,
            DEAL_ENTRY_INOUT=2,
            DEAL_ENTRY_OUT_BY=3,
            account_info=lambda: SimpleNamespace(
                balance=99.0,
                equity=99.0,
                trade_mode=2,
            ),
            history_deals_get=lambda *_args: deals,
            positions_get=lambda: (),
        )
        client = Mt5Client(
            settings(
                mt5_magic=115001,
                unified_candidate_mt5_magic=115101,
                trading_mode="live",
                live_trading_enabled=True,
                unified_candidate_demo_loss_streak_cooldown_minutes=60,
            )
        )
        client.connect = lambda: (True, None)
        with patch("app.mt5_client.mt5", fake_mt5):
            snapshot = client.risk_snapshot("unified_candidate")

        self.assertFalse(snapshot["actualIsDemo"])
        self.assertFalse(snapshot["lossStreakCooldownEligible"])
        self.assertFalse(snapshot["lossStreakCooldownApplied"])
        self.assertEqual(snapshot["rawConsecutiveLosses"], 1)
        self.assertEqual(snapshot["effectiveConsecutiveLosses"], 1)


if __name__ == "__main__":
    unittest.main()
