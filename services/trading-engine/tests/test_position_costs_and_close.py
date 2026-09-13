import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app.mt5_client import Mt5Client


def settings(**overrides):
    values = {
        "auto_trade_enabled": True,
        "trading_mode": "demo",
        "live_trading_enabled": False,
        "mt5_magic": 115001,
        "order_deviation_points": 10,
        "mt5_server_time_offset_seconds": 0,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


class FakeMt5:
    ACCOUNT_TRADE_MODE_DEMO = 0
    ACCOUNT_TRADE_MODE_REAL = 2
    POSITION_TYPE_BUY = 0
    ORDER_TYPE_BUY = 0
    ORDER_TYPE_SELL = 1
    TRADE_ACTION_DEAL = 1
    TRADE_RETCODE_DONE = 10009
    ORDER_TIME_GTC = 0
    ORDER_FILLING_RETURN = 2
    SYMBOL_FILLING_IOC = 2
    SYMBOL_FILLING_FOK = 1
    DEAL_ENTRY_IN = 0
    DEAL_ENTRY_OUT = 1
    DEAL_ENTRY_INOUT = 2

    def __init__(self):
        self.account_trade_mode = self.ACCOUNT_TRADE_MODE_DEMO
        self.position = SimpleNamespace(
            ticket=701,
            identifier=701,
            symbol="XAUUSD!",
            volume=0.01,
            price_open=100.0,
            price_current=101.0,
            sl=99.0,
            tp=102.0,
            profit=1.25,
            swap=-0.05,
            magic=115101,
            type=self.POSITION_TYPE_BUY,
            comment="u5-abc123",
            time=1000,
            time_msc=1_000_000,
        )
        self.info = SimpleNamespace(filling_mode=0)
        self.tick = SimpleNamespace(bid=101.0, ask=101.02)
        self.deals = [
            SimpleNamespace(
                ticket=8001,
                entry=self.DEAL_ENTRY_IN,
                profit=0.0,
                commission=-0.10,
                swap=0.0,
                fee=-0.02,
                symbol=self.position.symbol,
                price=100.0,
                volume=0.01,
                time_msc=1_704_067_140_000,
            ),
        ]
        self.sent = []

    def account_info(self):
        return SimpleNamespace(trade_mode=self.account_trade_mode)

    def positions_get(self, ticket=None):
        return (self.position,) if ticket == self.position.ticket else ()

    def symbol_info(self, symbol):
        return self.info if symbol == self.position.symbol else None

    def symbol_info_tick(self, symbol):
        return self.tick if symbol == self.position.symbol else None

    def order_check(self, request):
        return SimpleNamespace(retcode=0)

    def order_send(self, request):
        self.sent.append(dict(request))
        self.deals.append(
            SimpleNamespace(
                ticket=8002,
                entry=self.DEAL_ENTRY_OUT,
                profit=1.25,
                commission=-0.10,
                swap=-0.05,
                fee=-0.02,
                symbol=self.position.symbol,
                price=101.0,
                volume=0.01,
                reason=3,
                time_msc=1_704_067_200_123,
            )
        )
        return SimpleNamespace(retcode=self.TRADE_RETCODE_DONE)

    def history_deals_get(self, *args, **kwargs):
        return tuple(self.deals)


class PositionCostAndCloseTests(unittest.TestCase):
    @staticmethod
    def client(client_settings=None):
        client = Mt5Client(client_settings or settings())
        client.connect = lambda: (True, None)
        return client

    def test_position_exposes_conservative_net_liquidation_estimate(self):
        fake = FakeMt5()
        with patch("app.mt5_client.mt5", fake):
            payload = self.client()._position_dict(fake.position)

        self.assertAlmostEqual(payload["gross_position_profit"], 1.25)
        self.assertAlmostEqual(payload["swap"], -0.05)
        self.assertAlmostEqual(payload["incurred_entry_commission"], -0.10)
        self.assertAlmostEqual(payload["incurred_entry_fee"], -0.02)
        self.assertAlmostEqual(
            payload["estimated_symmetric_exit_friction"],
            -0.12,
        )
        self.assertAlmostEqual(
            payload["estimated_net_liquidation_profit"],
            0.96,
        )
        self.assertTrue(payload["transaction_cost_estimate_complete"])

    def test_position_stays_observable_when_deal_history_is_unavailable(self):
        fake = FakeMt5()
        fake.history_deals_get = lambda *args, **kwargs: (_ for _ in ()).throw(
            RuntimeError("terminal history unavailable")
        )
        with patch("app.mt5_client.mt5", fake):
            payload = self.client()._position_dict(fake.position)

        self.assertAlmostEqual(
            payload["estimated_net_liquidation_profit"],
            1.20,
        )
        self.assertFalse(payload["transaction_cost_estimate_complete"])
        self.assertEqual(
            payload["transaction_cost_estimate_source"],
            "history_unavailable_zero_fallback",
        )

    def test_close_exposes_gross_to_net_transaction_cost_breakdown(self):
        fake = FakeMt5()
        with patch("app.mt5_client.mt5", fake):
            response = self.client().close(fake.position.ticket)

        self.assertTrue(response.accepted)
        result = response.mt5_response
        assert result is not None
        self.assertAlmostEqual(result["gross_realized_pnl"], 1.25)
        self.assertAlmostEqual(result["commission"], -0.20)
        self.assertAlmostEqual(result["swap"], -0.05)
        self.assertAlmostEqual(result["fee"], -0.04)
        self.assertAlmostEqual(result["transaction_costs"], -0.29)
        self.assertAlmostEqual(result["realized_pnl"], 0.96)
        self.assertEqual(
            result["transaction_cost_breakdown"],
            {
                "commission": -0.20,
                "swap": -0.05,
                "fee": -0.04,
                "total": -0.29,
            },
        )
        self.assertEqual(result["exit_time_msc"], 1_704_067_200_123)
        self.assertEqual(result["exit_time"], 1_704_067_200)
        self.assertEqual(result["last_exit_reason_code"], 3)
        self.assertEqual(result["exit_deal_count"], 1)

    def test_close_does_not_claim_realized_history_for_entry_deal_only(self):
        fake = FakeMt5()
        fake.order_send = lambda request: SimpleNamespace(
            retcode=fake.TRADE_RETCODE_DONE
        )
        with patch("app.mt5_client.mt5", fake):
            response = self.client().close(fake.position.ticket)

        self.assertTrue(response.accepted)
        result = response.mt5_response
        assert result is not None
        self.assertFalse(result["realized_pnl_history_available"])
        self.assertNotIn("exit_time_msc", result)
        self.assertNotIn("exit_time", result)
        self.assertNotIn("exit_price", result)
        self.assertNotIn("exit_deal_count", result)

    def test_close_fails_closed_if_terminal_account_is_not_demo(self):
        fake = FakeMt5()
        fake.account_trade_mode = fake.ACCOUNT_TRADE_MODE_REAL
        with patch("app.mt5_client.mt5", fake):
            response = self.client().close(fake.position.ticket)

        self.assertTrue(response.blocked)
        self.assertIn(
            "ACTUAL_MT5_ACCOUNT_NOT_DEMO",
            response.block_reasons,
        )
        self.assertEqual(fake.sent, [])

    def test_close_requires_demo_configuration_too(self):
        fake = FakeMt5()
        with patch("app.mt5_client.mt5", fake):
            response = self.client(
                settings(trading_mode="live", live_trading_enabled=True)
            ).close(fake.position.ticket)

        self.assertTrue(response.blocked)
        self.assertIn("POSITION_CLOSE_DEMO_ONLY", response.block_reasons)
        self.assertEqual(fake.sent, [])


if __name__ == "__main__":
    unittest.main()
