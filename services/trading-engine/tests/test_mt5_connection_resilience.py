import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app.mt5_client import Mt5Client


def settings(**overrides):
    values = {
        "mt5_enabled": True,
        "mt5_login": 123,
        "mt5_password": "secret",
        "mt5_server": "Demo",
        "mt5_path": "terminal64.exe",
        "mt5_timeout_ms": 100,
        "mt5_connect_timeout_ms": 100,
        "mt5_connect_failure_cooldown_seconds": 30,
        "trading_mode": "demo",
        "live_trading_enabled": False,
        "account_mode_block_reason": lambda _actual_demo: None,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


class FakeMt5:
    ACCOUNT_TRADE_MODE_DEMO = 0

    def __init__(self):
        self.initialize_calls = 0
        self.shutdown_calls = 0

    def initialize(self, **_kwargs):
        self.initialize_calls += 1
        return False

    def last_error(self):
        return (-10005, "IPC timeout")

    def shutdown(self):
        self.shutdown_calls += 1


class Mt5ConnectionResilienceTests(unittest.TestCase):
    def test_failed_initialize_is_cooled_down(self):
        fake = FakeMt5()
        client = Mt5Client(settings())
        with patch("app.mt5_client.mt5", fake):
            first = client.connect()
            second = client.connect()

        self.assertFalse(first[0])
        self.assertFalse(second[0])
        self.assertEqual(fake.initialize_calls, 1)
        self.assertGreaterEqual(fake.shutdown_calls, 1)
        self.assertEqual(second[1], first[1])
        self.assertEqual(client.connection_status()["status"], "unavailable")

    def test_success_clears_previous_failure_state(self):
        class RecoveringMt5(FakeMt5):
            def __init__(self):
                super().__init__()
                self.account = SimpleNamespace(trade_mode=self.ACCOUNT_TRADE_MODE_DEMO)

            def initialize(self, **_kwargs):
                self.initialize_calls += 1
                return True

            def account_info(self):
                return self.account

        fake = RecoveringMt5()
        client = Mt5Client(settings())
        client._last_connect_failure_at = 0.0
        client._last_connect_failure_reason = "old"
        with patch("app.mt5_client.mt5", fake):
            result = client.connect()

        self.assertEqual(result, (True, None))
        self.assertEqual(client.connection_status()["status"], "connected")
        self.assertIsNone(client._last_connect_failure_reason)


if __name__ == "__main__":
    unittest.main()
