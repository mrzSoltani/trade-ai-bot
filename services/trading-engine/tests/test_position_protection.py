import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app.mt5_client import Mt5Client
from app.schemas import PositionProtectionRequest


def settings(**overrides):
    values = {
        "auto_trade_enabled": True,
        "trading_mode": "demo",
        "live_trading_enabled": False,
        "mt5_magic": 115001,
        "unified_candidate_mt5_magic": 115101,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


class FakeMt5:
    ACCOUNT_TRADE_MODE_DEMO = 0
    ACCOUNT_TRADE_MODE_REAL = 2
    POSITION_TYPE_BUY = 0
    POSITION_TYPE_SELL = 1
    TRADE_ACTION_SLTP = 6
    TRADE_RETCODE_DONE = 10009
    TRADE_RETCODE_NO_CHANGES = 10025

    def __init__(self):
        self.account_trade_mode = self.ACCOUNT_TRADE_MODE_DEMO
        self.position = SimpleNamespace(
            ticket=701,
            symbol="XAUUSD!",
            type=self.POSITION_TYPE_BUY,
            sl=99.0,
            tp=102.0,
            magic=115101,
            comment="u5-abc123",
        )
        self.info = SimpleNamespace(
            point=.01,
            trade_tick_size=.01,
            trade_stops_level=10,
            trade_freeze_level=0,
            digits=2,
        )
        self.tick = SimpleNamespace(bid=101.0, ask=101.02)
        self.checked = []
        self.sent = []

    def account_info(self):
        return SimpleNamespace(trade_mode=self.account_trade_mode)

    def positions_get(self, ticket=None):
        if ticket == self.position.ticket:
            return (self.position,)
        return ()

    def symbol_info(self, symbol):
        return self.info if symbol == self.position.symbol else None

    def symbol_info_tick(self, symbol):
        return self.tick if symbol == self.position.symbol else None

    def order_check(self, request):
        self.checked.append(dict(request))
        return SimpleNamespace(retcode=0)

    def order_send(self, request):
        self.sent.append(dict(request))
        self.position.sl = request["sl"]
        return SimpleNamespace(retcode=self.TRADE_RETCODE_DONE)


def request(stop_loss=100.95):
    return PositionProtectionRequest(
        position_ticket=701,
        strategy="unified_candidate",
        stop_loss=stop_loss,
        policy_version="broker-demo-adaptive-trailing-v1",
        reason="ADAPTIVE_MFE_TRAIL_ACTIVATED",
    )


class PositionProtectionTests(unittest.TestCase):
    def client(self, client_settings=None):
        client = Mt5Client(client_settings or settings())
        client.connect = lambda: (True, None)
        return client

    def test_tightens_server_side_stop_and_respects_broker_distance(self):
        fake = FakeMt5()
        with patch("app.mt5_client.mt5", fake):
            response = self.client().protect_position(request())

        self.assertTrue(response.accepted)
        self.assertFalse(response.blocked)
        self.assertEqual(fake.sent[0]["action"], fake.TRADE_ACTION_SLTP)
        self.assertEqual(fake.sent[0]["sl"], 100.9)
        self.assertEqual(fake.sent[0]["tp"], 102.0)
        self.assertEqual(response.mt5_response["applied_stop_loss"], 100.9)
        self.assertTrue(response.mt5_response["server_side"])

    def test_never_widens_an_existing_stop(self):
        fake = FakeMt5()
        fake.position.sl = 100.9
        with patch("app.mt5_client.mt5", fake):
            response = self.client().protect_position(request(100.5))

        self.assertTrue(response.accepted)
        self.assertFalse(response.blocked)
        self.assertEqual(fake.sent, [])
        self.assertFalse(response.mt5_response["modified"])
        self.assertTrue(response.mt5_response["idempotent"])
        self.assertEqual(response.mt5_response["applied_stop_loss"], 100.9)

    def test_protection_endpoint_is_demo_only(self):
        fake = FakeMt5()
        with patch("app.mt5_client.mt5", fake):
            response = self.client(
                settings(trading_mode="live", live_trading_enabled=True)
            ).protect_position(request())

        self.assertTrue(response.blocked)
        self.assertIn(
            "PROFIT_PROTECTION_DEMO_ONLY",
            response.block_reasons,
        )
        self.assertEqual(fake.sent, [])

    def test_rejects_a_position_not_owned_by_the_strategy(self):
        fake = FakeMt5()
        fake.position.magic = 999
        fake.position.comment = "manual"
        with patch("app.mt5_client.mt5", fake):
            response = self.client().protect_position(request())

        self.assertTrue(response.blocked)
        self.assertIn(
            "POSITION_NOT_OWNED_BY_STRATEGY",
            response.block_reasons,
        )
        self.assertEqual(fake.sent, [])

    def test_protection_fails_closed_if_terminal_account_is_not_demo(self):
        fake = FakeMt5()
        fake.account_trade_mode = fake.ACCOUNT_TRADE_MODE_REAL
        with patch("app.mt5_client.mt5", fake):
            response = self.client().protect_position(request())

        self.assertTrue(response.blocked)
        self.assertIn(
            "ACTUAL_MT5_ACCOUNT_NOT_DEMO",
            response.block_reasons,
        )
        self.assertEqual(fake.sent, [])


if __name__ == "__main__":
    unittest.main()
