import unittest
from datetime import datetime, timezone

from pydantic import ValidationError

from app.schemas import BrokerMinimumDistanceLineage


class BrokerMinimumDistanceLineageTests(unittest.TestCase):
    def value(self, **overrides):
        value = {
            "contract_version": "broker-minimum-distance-lineage-v1",
            "broker_symbol": "XAUUSD",
            "stops_level": 25,
            "point": 0.01,
            "broker_minimum_distance_price": 0.25,
            "observed_at": datetime(2026, 8, 21, tzinfo=timezone.utc),
            "metadata_version": "mt5-symbol-info-runtime-v1",
            "provenance": (
                "MetaTrader5.symbol_info.trade_stops_level_x_point"
            ),
        }
        value.update(overrides)
        return value

    def test_exact_mt5_product_is_versioned_and_serializable(self):
        lineage = BrokerMinimumDistanceLineage(**self.value())
        payload = lineage.model_dump(mode="json")
        self.assertEqual(payload["broker_minimum_distance_price"], 0.25)
        self.assertEqual(payload["stops_level"], 25)
        self.assertEqual(payload["point"], 0.01)
        self.assertEqual(
            payload["contract_version"],
            "broker-minimum-distance-lineage-v1",
        )

    def test_inconsistent_product_fails_closed(self):
        with self.assertRaises(ValidationError):
            BrokerMinimumDistanceLineage(
                **self.value(broker_minimum_distance_price=0.20)
            )

    def test_unversioned_or_non_positive_point_fails_closed(self):
        with self.assertRaises(ValidationError):
            BrokerMinimumDistanceLineage(
                **self.value(contract_version="legacy")
            )
        with self.assertRaises(ValidationError):
            BrokerMinimumDistanceLineage(**self.value(point=0.0))


if __name__ == "__main__":
    unittest.main()
