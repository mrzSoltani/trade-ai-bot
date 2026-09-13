import math
import unittest
from datetime import datetime, timedelta, timezone

from pydantic import ValidationError

from app.features import REGIME_LABELS, calculate
from app.schemas import Candle, FeatureRequest


def candles(count: int = 240) -> list[Candle]:
    start = datetime(2025, 1, 6, tzinfo=timezone.utc)
    output: list[Candle] = []
    for index in range(count):
        price = 1.1 + index * 0.00005
        output.append(
            Candle(
                timestamp=start + timedelta(minutes=index),
                open=price,
                high=price + 0.0001,
                low=price - 0.0001,
                close=price + 0.00002,
                tickVolume=100 + index % 10,
                spread=10,
            )
        )
    return output


class FeatureEngineTests(unittest.TestCase):
    def test_regime_is_probability_distribution(self) -> None:
        result = calculate(
            [item.model_dump(by_alias=False) for item in candles()]
        )
        probabilities = result["features"]["regimeProbabilities"]
        self.assertEqual(set(probabilities), set(REGIME_LABELS))
        self.assertAlmostEqual(sum(probabilities.values()), 1.0, places=12)
        self.assertTrue(
            all(0 <= value <= 1 for value in probabilities.values())
        )
        self.assertTrue(
            0 <= result["features"]["regimeEntropy"] <= 1
        )

    def test_future_mutation_cannot_change_past_snapshot(self) -> None:
        source = candles()
        as_of = source[119].timestamp
        first = calculate(
            [item.model_dump(by_alias=False) for item in source],
            as_of=as_of,
        )
        for item in source[120:]:
            item.open *= 2
            item.high *= 2
            item.low *= 2
            item.close *= 2
        second = calculate(
            [item.model_dump(by_alias=False) for item in source],
            as_of=as_of,
        )
        self.assertEqual(first, second)
        self.assertEqual(first["dataQuality"]["visibleCandleCount"], 120)

    def test_delayed_candle_is_not_visible_before_available_time(self) -> None:
        source = candles(60)
        source[-1].available_time = source[-1].timestamp + timedelta(
            minutes=10
        )
        result = calculate(
            [item.model_dump(by_alias=False) for item in source],
            as_of=source[-1].timestamp,
        )
        self.assertEqual(result["dataQuality"]["visibleCandleCount"], 59)
        self.assertEqual(result["timestamp"], source[-2].timestamp.isoformat())

    def test_missing_volume_and_spread_are_masked_not_fabricated(self) -> None:
        source = candles()
        source[-1].tick_volume = None
        source[-1].real_volume = None
        source[-1].spread = None
        result = calculate(
            [item.model_dump(by_alias=False) for item in source]
        )
        mask = result["dataQuality"]["missingMask"]
        self.assertTrue(mask["tickVolume"])
        self.assertTrue(mask["realVolume"])
        self.assertTrue(mask["spread"])

    def test_schema_rejects_naive_time_and_non_finite_price(self) -> None:
        with self.assertRaises(ValidationError):
            Candle(
                timestamp=datetime(2025, 1, 1),
                open=1,
                high=1,
                low=1,
                close=1,
            )
        with self.assertRaises(ValidationError):
            Candle(
                timestamp=datetime.now(timezone.utc),
                open=math.inf,
                high=1,
                low=1,
                close=1,
            )

    def test_request_rejects_non_chronological_candles(self) -> None:
        source = candles(50)
        source[20], source[21] = source[21], source[20]
        with self.assertRaises(ValidationError):
            FeatureRequest(
                symbol="EURUSD",
                timeframe="M1",
                candles=source,
            )

    def test_request_enforces_bar_close_availability(self) -> None:
        source = candles(50)
        source[-1].available_time = source[-1].timestamp
        payload = FeatureRequest(
            symbol="EURUSD",
            timeframe="M5",
            asOf=source[-1].timestamp,
            candles=source,
        )
        self.assertEqual(
            payload.candles[-1].available_time,
            source[-1].timestamp + timedelta(minutes=5),
        )
        with self.assertRaises(ValueError) as context:
            calculate(
                [
                    item.model_dump(by_alias=False)
                    for item in payload.candles
                ],
                as_of=payload.as_of,
            )
        self.assertEqual(
            str(context.exception),
            "INSUFFICIENT_POINT_IN_TIME_CANDLES",
        )

    def test_request_rejects_unsupported_timeframe(self) -> None:
        with self.assertRaises(ValidationError):
            FeatureRequest(
                symbol="EURUSD",
                timeframe="M2",
                candles=candles(50),
            )


if __name__ == "__main__":
    unittest.main()
