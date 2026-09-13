from __future__ import annotations

import unittest

from fastapi import HTTPException

from app.main import _validate_artifact_payload, _validate_request
from app.schemas import PredictionRequest


IDENTITY_NAMES = [
    "symbol_eurusd",
    "symbol_gbpusd",
    "symbol_usdjpy",
    "symbol_xauusd",
    "symbol_djiusd",
    "symbol_other",
    "asset_class_fx",
    "asset_class_metal",
    "asset_class_equity_index",
    "asset_class_other",
]
FEATURE_NAMES = [f"feature_{index}" for index in range(232)] + IDENTITY_NAMES
XAU_IDENTITY = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]


def _payload() -> dict[str, object]:
    return {
        "model": object(),
        "model_version": "unified-xau-v5",
        "model_type": "unified_market_5m",
        "algorithm": "lightgbm",
        "artifact_schema_version": 5,
        "feature_count": 242,
        "feature_names": FEATURE_NAMES,
        "state_version": "unified-market-v7",
        "feature_set_version": "unified-market-v7",
        "training_symbol": "XAUUSD",
        "horizon_minutes": 5,
        "symbols": ["XAUUSD"],
        "per_symbol_contract_version": "unified-per-symbol-estimator-v1",
        "pooled_estimator": False,
        "metadata": {
            "training_symbol": "XAUUSD",
            "horizon_minutes": 5,
            "symbols": ["XAUUSD"],
            "per_symbol_contract": {
                "version": "unified-per-symbol-estimator-v1",
                "training_symbol": "XAUUSD",
                "horizon_minutes": 5,
                "estimator_count": 1,
                "pooled_estimator": False,
            },
        },
    }


def _request(symbol: str | None = "XAUUSD") -> PredictionRequest:
    return PredictionRequest(
        model_version="unified-xau-v5",
        model_type="unified_market_5m",
        features=[0.0] * 232 + XAU_IDENTITY,
        feature_names=FEATURE_NAMES,
        state_version="unified-market-v7",
        feature_set_version="unified-market-v7",
        symbol=symbol,
        timeframe="M1",
    )


class UnifiedPerSymbolInferenceTests(unittest.TestCase):
    def test_exact_symbol_artifact_and_row_identity_are_accepted(self) -> None:
        payload = _payload()
        request = _request()

        self.assertIs(
            _validate_artifact_payload(payload, request, True),
            payload,
        )
        values, names = _validate_request(request, payload)
        self.assertEqual(values.shape, (1, 242))
        self.assertEqual(names, FEATURE_NAMES)

    def test_request_symbol_is_required_and_must_match_artifact(self) -> None:
        with self.assertRaises(HTTPException) as raised:
            _validate_artifact_payload(_payload(), _request(None), True)
        self.assertEqual(
            raised.exception.detail,
            "UNIFIED_PREDICTION_SYMBOL_REQUIRED",
        )

        with self.assertRaises(HTTPException) as raised:
            _validate_artifact_payload(_payload(), _request("EURUSD"), True)
        self.assertEqual(
            raised.exception.detail,
            "UNIFIED_PREDICTION_SYMBOL_MISMATCH",
        )

    def test_legacy_or_pooled_unified_artifact_is_never_served(self) -> None:
        legacy = {**_payload(), "artifact_schema_version": 3}
        with self.assertRaises(HTTPException) as raised:
            _validate_artifact_payload(legacy, _request(), True)
        self.assertEqual(
            raised.exception.detail,
            "UNIFIED_PER_SYMBOL_ARTIFACT_REQUIRED",
        )

        pooled = {**_payload(), "pooled_estimator": True}
        with self.assertRaises(HTTPException) as raised:
            _validate_artifact_payload(pooled, _request(), True)
        self.assertEqual(
            raised.exception.detail,
            "UNIFIED_PER_SYMBOL_ARTIFACT_REQUIRED",
        )

    def test_input_identity_must_match_training_symbol(self) -> None:
        request = _request()
        request.features[-10:] = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
        with self.assertRaises(HTTPException) as raised:
            _validate_request(request, _payload())
        self.assertEqual(
            raised.exception.detail,
            "UNIFIED_PREDICTION_SYMBOL_IDENTITY_MISMATCH",
        )


if __name__ == "__main__":
    unittest.main()
