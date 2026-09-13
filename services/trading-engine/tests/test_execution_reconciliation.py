import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app.mt5_client import Mt5Client, _mt5_comment


def settings():
    return SimpleNamespace(
        mt5_magic=115001,
        unified_candidate_mt5_magic=115101,
        mt5_server_time_offset_seconds=0,
        allowed_symbols={"XAUUSD"},
    )


class ExecutionReconciliationTests(unittest.TestCase):
    def client(self):
        client = Mt5Client(settings())
        client._resolve_symbol = lambda _symbol: (
            SimpleNamespace(),
            "XAUUSD!",
        )
        return client

    def test_comment_uses_broker_persisted_boundary(self):
        self.assertEqual(
            _mt5_comment("unified-demo-d08e7fa"),
            "unified-demo-d08",
        )

    def test_recovers_position_by_broker_order_ticket_from_json_ledger(self):
        position = SimpleNamespace(
            ticket=94986081,
            identifier=94986081,
            symbol="XAUUSD!",
            volume=0.01,
            price_open=4094.63,
            price_current=4094.70,
            sl=4092.01,
            tp=4100.14,
            profit=0.07,
            magic=115001,
            type=0,
            # Simulate a broker that truncated the legacy 20-char request.
            comment="unified-demo-d08",
            time=100,
            time_msc=100_000,
        )
        fake_mt5 = SimpleNamespace(
            POSITION_TYPE_BUY=0,
            POSITION_TYPE_SELL=1,
            DEAL_ENTRY_IN=0,
            DEAL_ENTRY_INOUT=2,
            DEAL_TYPE_BUY=0,
            DEAL_TYPE_SELL=1,
            positions_get=lambda **_kwargs: (position,),
        )
        request = {
            "symbol": "XAUUSD",
            "direction": "buy",
            "lot": 0.01,
            "executionComment": "unified-demo-d08e7fa",
        }

        with patch("app.mt5_client.mt5", fake_mt5):
            evidence = self.client()._broker_execution_evidence(
                request,
                90,
                {"order": 94986081, "deal": 90175658},
            )

        self.assertIsNotNone(evidence)
        self.assertEqual(evidence["broker_state"], "open_position")
        self.assertEqual(evidence["position_ticket"], 94986081)

    def test_never_matches_a_different_ticket_with_a_different_comment(self):
        position = SimpleNamespace(
            ticket=94986082,
            symbol="XAUUSD!",
            volume=0.01,
            magic=115001,
            type=0,
            comment="unified-demo-fff",
        )
        fake_mt5 = SimpleNamespace(
            POSITION_TYPE_BUY=0,
            POSITION_TYPE_SELL=1,
            DEAL_ENTRY_IN=0,
            DEAL_ENTRY_INOUT=2,
            DEAL_TYPE_BUY=0,
            DEAL_TYPE_SELL=1,
            positions_get=lambda **_kwargs: (position,),
            history_deals_get=lambda *_args, **_kwargs: (),
        )
        request = {
            "symbol": "XAUUSD",
            "direction": "buy",
            "lot": 0.01,
            "executionComment": "unified-demo-d08e7fa",
        }

        with patch("app.mt5_client.mt5", fake_mt5):
            evidence = self.client()._broker_execution_evidence(
                request,
                90,
                {"order": 94986081},
            )

        self.assertIsNone(evidence)

    def test_unified_candidate_cannot_pyramid_the_same_symbol(self):
        position = SimpleNamespace(
            magic=115001,
            comment="unified-demo-d08",
        )
        fake_mt5 = SimpleNamespace(
            positions_get=lambda **_kwargs: (position,),
        )
        with patch("app.mt5_client.mt5", fake_mt5):
            reasons = self.client()._strategy_position_reasons(
                "unified_candidate",
                "XAUUSD!",
            )
        self.assertEqual(
            reasons,
            ["UNIFIED_CANDIDATE_SYMBOL_POSITION_ALREADY_OPEN"],
        )

    def test_new_candidate_magic_blocks_even_if_broker_truncates_comment(self):
        position = SimpleNamespace(
            magic=115101,
            comment="",
        )
        fake_mt5 = SimpleNamespace(
            positions_get=lambda **_kwargs: (position,),
        )
        with patch("app.mt5_client.mt5", fake_mt5):
            reasons = self.client()._strategy_position_reasons(
                "unified_candidate",
                "XAUUSD!",
            )
        self.assertEqual(
            reasons,
            ["UNIFIED_CANDIDATE_SYMBOL_POSITION_ALREADY_OPEN"],
        )

    def test_generic_fast_position_does_not_block_candidate_entry(self):
        position = SimpleNamespace(
            magic=115001,
            comment="fast-scalp-open",
        )
        fake_mt5 = SimpleNamespace(
            positions_get=lambda **_kwargs: (position,),
        )
        with patch("app.mt5_client.mt5", fake_mt5):
            reasons = self.client()._strategy_position_reasons(
                "unified_candidate",
                "XAUUSD!",
            )
        self.assertEqual(reasons, [])


if __name__ == "__main__":
    unittest.main()
