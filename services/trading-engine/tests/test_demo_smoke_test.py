import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app.config import Settings
from app.mt5_client import Mt5Client
from app.schemas import DemoSmokeTestRequest


def smoke_settings(**overrides):
    values = {
        "mt5_enabled": True,
        "demo_smoke_test_enabled": True,
        "demo_smoke_test_magic": 9115001,
        "mt5_magic": 115001,
        "trading_mode": "demo",
        "live_trading_enabled": False,
        "allowed_symbols": {"EURUSD"},
        "order_deviation_points": 10,
        "max_spread_for": lambda _symbol, _strategy="standard": 18,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


class FakeMt5:
    ACCOUNT_TRADE_MODE_DEMO = 0
    ACCOUNT_TRADE_MODE_REAL = 2
    ACCOUNT_MARGIN_MODE_RETAIL_HEDGING = 2
    SYMBOL_TRADE_MODE_DISABLED = 0
    SYMBOL_TRADE_MODE_LONGONLY = 1
    SYMBOL_TRADE_MODE_SHORTONLY = 2
    SYMBOL_TRADE_MODE_CLOSEONLY = 3
    SYMBOL_TRADE_MODE_FULL = 4
    SYMBOL_FILLING_FOK = 1
    SYMBOL_FILLING_IOC = 2
    ORDER_FILLING_FOK = 0
    ORDER_FILLING_IOC = 1
    ORDER_FILLING_RETURN = 2
    TRADE_ACTION_DEAL = 1
    ORDER_TYPE_BUY = 0
    ORDER_TYPE_SELL = 1
    POSITION_TYPE_BUY = 0
    POSITION_TYPE_SELL = 1
    ORDER_TIME_GTC = 0
    TRADE_RETCODE_DONE = 10009
    DEAL_ENTRY_IN = 0
    DEAL_ENTRY_OUT = 1
    DEAL_ENTRY_INOUT = 2
    DEAL_ENTRY_OUT_BY = 3

    def __init__(self) -> None:
        self.positions = []
        self.deals = {}
        self.checked_requests = []
        self.sent_requests = []
        self.reject_next_check = False
        self.position_comment_limit = None
        self.next_ticket = 7000
        self.info = SimpleNamespace(
            name="EURUSD",
            visible=True,
            point=0.00001,
            volume_min=0.01,
            volume_max=100.0,
            volume_step=0.01,
            trade_mode=self.SYMBOL_TRADE_MODE_FULL,
            trade_stops_level=10,
            trade_freeze_level=0,
            digits=5,
            filling_mode=self.SYMBOL_FILLING_IOC,
        )
        self.tick = SimpleNamespace(bid=1.10000, ask=1.10010)
        self.account = SimpleNamespace(
            trade_mode=self.ACCOUNT_TRADE_MODE_DEMO,
            margin_mode=self.ACCOUNT_MARGIN_MODE_RETAIL_HEDGING,
            trade_allowed=True,
            trade_expert=True,
        )
        self.terminal = SimpleNamespace(
            connected=True,
            trade_allowed=True,
            tradeapi_disabled=False,
        )

    def account_info(self):
        return self.account

    def terminal_info(self):
        return self.terminal

    def symbol_info(self, symbol):
        return self.info if symbol == "EURUSD" else None

    def symbol_select(self, _symbol, _selected):
        return True

    def symbols_get(self):
        return [self.info]

    def symbol_info_tick(self, symbol):
        return self.tick if symbol == "EURUSD" else None

    def positions_get(self, symbol=None, ticket=None):
        positions = list(self.positions)
        if symbol is not None:
            positions = [item for item in positions if item.symbol == symbol]
        if ticket is not None:
            positions = [item for item in positions if item.ticket == ticket]
        return tuple(positions)

    def order_check(self, request):
        self.checked_requests.append(dict(request))
        if self.reject_next_check:
            self.reject_next_check = False
            return SimpleNamespace(retcode=10013)
        return SimpleNamespace(retcode=0)

    def order_send(self, request):
        self.sent_requests.append(dict(request))
        if "position" not in request:
            ticket = self.next_ticket
            self.next_ticket += 1
            position = SimpleNamespace(
                ticket=ticket,
                identifier=ticket,
                symbol=request["symbol"],
                volume=request["volume"],
                price_open=request["price"],
                price_current=request["price"],
                sl=request["sl"],
                tp=request["tp"],
                profit=0.0,
                magic=request["magic"],
                type=request["type"],
                comment=(
                    request["comment"][: self.position_comment_limit]
                    if self.position_comment_limit is not None
                    else request["comment"]
                ),
                time=1,
                time_msc=1,
            )
            self.positions.append(position)
            self.deals[ticket] = [
                SimpleNamespace(
                    magic=request["magic"],
                    entry=self.DEAL_ENTRY_IN,
                    profit=0.0,
                    commission=-0.02,
                    swap=0.0,
                    fee=0.0,
                )
            ]
            return SimpleNamespace(retcode=self.TRADE_RETCODE_DONE, order=ticket)
        ticket = request["position"]
        self.positions = [item for item in self.positions if item.ticket != ticket]
        self.deals.setdefault(ticket, []).append(
            SimpleNamespace(
                magic=request["magic"],
                entry=self.DEAL_ENTRY_OUT,
                profit=-0.08,
                commission=0.0,
                swap=0.0,
                fee=0.0,
            )
        )
        return SimpleNamespace(retcode=self.TRADE_RETCODE_DONE, order=ticket)

    def history_deals_get(self, position=None):
        return tuple(self.deals.get(position, []))


class DemoSmokeTestTests(unittest.TestCase):
    def client(self, settings=None):
        client = Mt5Client(settings or smoke_settings())
        client.connect = lambda: (True, None)
        return client

    def test_is_disabled_by_default_gate(self):
        self.assertFalse(
            Settings.model_fields["demo_smoke_test_enabled"].default
        )
        fake = FakeMt5()
        with patch("app.mt5_client.mt5", fake):
            response = self.client(
                smoke_settings(demo_smoke_test_enabled=False)
            ).demo_smoke_test(
                DemoSmokeTestRequest(symbol="EURUSD", count=1, hold_seconds=3)
            )
        self.assertTrue(response.blocked)
        self.assertIn("DEMO_SMOKE_TEST_DISABLED", response.block_reasons)
        self.assertEqual(fake.sent_requests, [])

    def test_blocks_wide_spread_before_order_check(self):
        fake = FakeMt5()
        fake.tick.ask = 1.10100
        with patch("app.mt5_client.mt5", fake):
            response = self.client().demo_smoke_test(
                DemoSmokeTestRequest(symbol="EURUSD", count=1, hold_seconds=3)
            )
        self.assertFalse(response.success)
        self.assertEqual(response.cycles[0].error, "SPREAD_TOO_WIDE")
        self.assertEqual(fake.checked_requests, [])
        self.assertEqual(fake.sent_requests, [])

    def test_requires_actual_demo_and_hedging_account(self):
        fake = FakeMt5()
        fake.account.trade_mode = fake.ACCOUNT_TRADE_MODE_REAL
        fake.account.margin_mode = 0
        with patch("app.mt5_client.mt5", fake):
            response = self.client().demo_smoke_test(
                DemoSmokeTestRequest(symbol="EURUSD", count=1, hold_seconds=3)
            )
        self.assertTrue(response.blocked)
        self.assertIn("MT5_DEMO_ACCOUNT_REQUIRED", response.block_reasons)
        self.assertIn(
            "HEDGING_ACCOUNT_REQUIRED_FOR_SMOKE_TEST",
            response.block_reasons,
        )
        self.assertEqual(fake.sent_requests, [])

    def test_opens_verifies_and_closes_sequential_cycles(self):
        fake = FakeMt5()
        with (
            patch("app.mt5_client.mt5", fake),
            patch("app.mt5_client.time.sleep", return_value=None),
        ):
            response = self.client().demo_smoke_test(
                DemoSmokeTestRequest(symbol="EURUSD", count=2, hold_seconds=3)
            )
        self.assertTrue(response.success)
        self.assertEqual(response.completed_count, 2)
        self.assertEqual(len(response.cycles), 2)
        self.assertEqual(fake.positions, [])
        self.assertEqual(len(fake.sent_requests), 4)
        self.assertEqual(len(fake.checked_requests), 4)
        self.assertAlmostEqual(response.total_realized_pnl, -0.20)
        for cycle in response.cycles:
            self.assertTrue(cycle.opened)
            self.assertTrue(cycle.verified)
            self.assertTrue(cycle.closed)
            self.assertEqual(cycle.lot, 0.01)
            self.assertIsNotNone(cycle.position_ticket)
        for sent in fake.sent_requests:
            self.assertEqual(sent["magic"], 9115001)
            self.assertLessEqual(sent["volume"], 0.01)
            self.assertTrue(sent["comment"].startswith("fsmk"))
            self.assertLessEqual(len(sent["comment"]), 13)
        open_requests = [item for item in fake.sent_requests if "position" not in item]
        self.assertTrue(all(item["sl"] > 0 and item["tp"] > 0 for item in open_requests))

    def test_stops_on_first_order_check_failure(self):
        fake = FakeMt5()
        fake.reject_next_check = True
        with patch("app.mt5_client.mt5", fake):
            response = self.client().demo_smoke_test(
                DemoSmokeTestRequest(symbol="EURUSD", count=3, hold_seconds=3)
            )
        self.assertFalse(response.success)
        self.assertFalse(response.blocked)
        self.assertTrue(response.stopped_early)
        self.assertEqual(response.completed_count, 0)
        self.assertEqual(len(response.cycles), 1)
        self.assertEqual(
            response.cycles[0].error,
            "MT5_SMOKE_OPEN_CHECK_REJECTED",
        )
        self.assertEqual(fake.sent_requests, [])

    def test_accepts_broker_truncated_position_comment_and_still_closes(self):
        fake = FakeMt5()
        fake.position_comment_limit = 10
        with (
            patch("app.mt5_client.mt5", fake),
            patch("app.mt5_client.time.sleep", return_value=None),
        ):
            response = self.client().demo_smoke_test(
                DemoSmokeTestRequest(symbol="EURUSD", count=1, hold_seconds=3)
            )
        self.assertTrue(response.success)
        self.assertEqual(response.completed_count, 1)
        self.assertEqual(fake.positions, [])
        self.assertTrue(response.cycles[0].verified)
        self.assertTrue(response.cycles[0].closed)


if __name__ == "__main__":
    unittest.main()
