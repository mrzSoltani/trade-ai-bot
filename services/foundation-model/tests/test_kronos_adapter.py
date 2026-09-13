import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from app.forecast import ForecastConfig, _provider_family, forecast_batch
from app.kronos_adapter import (
    KRONOS_FAST_PROFIT_CONTRACT_VERSION,
    KRONOS_OHLC_PROJECTION_CONTRACT_VERSION,
    KRONOS_OHLCV_CONTRACT_VERSION,
    load_kronos_predictor,
    prepare_kronos_series,
)


def _config(**overrides: object) -> ForecastConfig:
    values: dict[str, object] = {
        "provider": "kronos",
        "model_id": "NeoQuasar/Kronos-mini",
        "cache_dir": Path(".").resolve(),
        "local_files_only": True,
        "min_direction_probability": 0.55,
        "minimum_edge_return": 0.00005,
        "torch_threads": 1,
        "kronos_sample_paths": 5,
    }
    values.update(overrides)
    return ForecastConfig(**values)


def _series(context_length: int = 64, prediction_length: int = 4) -> dict[str, object]:
    timestamps = pd.date_range(
        "2026-08-08T00:00:00Z",
        periods=context_length,
        freq="15min",
    )
    closes = np.linspace(100.0, 101.0, context_length)
    opens = closes - 0.02
    highs = np.maximum(opens, closes) + 0.08
    lows = np.minimum(opens, closes) - 0.08
    decision = timestamps[-1] + pd.Timedelta(minutes=15)
    future = pd.date_range(decision, periods=prediction_length, freq="15min")
    return {
        "symbol": "xauusd",
        "timeframe": "m15",
        "timestamp": decision.isoformat(),
        "timestamps": [value.isoformat() for value in timestamps],
        "futureTimestamps": [value.isoformat() for value in future],
        "opens": opens.tolist(),
        "highs": highs.tolist(),
        "lows": lows.tolist(),
        "closes": closes.tolist(),
        "volumes": np.linspace(100, 200, context_length).tolist(),
        "volumeSemantics": "broker_tick_volume",
        "transactionCostReturn": 0.0001,
        "fastProfitRiskReturn": 0.002,
        "marketDataContract": {
            "version": KRONOS_OHLCV_CONTRACT_VERSION,
            "pointInTimeSafe": True,
            "closedCandlesOnly": True,
            "timestampsAreBarOpen": True,
            "noFutureTargetLeakage": True,
        },
    }


def _official_repository(root: Path) -> Path:
    model = root / "model"
    model.mkdir(parents=True)
    for source_file in (model / "__init__.py", model / "kronos.py", model / "module.py"):
        source_file.write_text("# test fixture\n", encoding="utf-8")
    (root / "LICENSE").write_text("MIT test fixture\n", encoding="utf-8")
    return root


class _FakePredictor:
    def __init__(self) -> None:
        self.calls = 0

    def predict(
        self,
        frame: pd.DataFrame,
        historical_timestamps: pd.Series,
        future_timestamps: pd.Series,
        **kwargs: object,
    ) -> pd.DataFrame:
        del historical_timestamps
        self.calls += 1
        self.last_kwargs = kwargs
        last = float(frame["close"].iloc[-1])
        # Three upward, one downward and one cost-band-flat sampled path.
        final_moves = [0.01, 0.008, 0.006, -0.007, 0.00005]
        move = final_moves[(self.calls - 1) % len(final_moves)]
        closes = np.linspace(last * (1 + move / len(future_timestamps)), last * (1 + move), len(future_timestamps))
        opens = np.concatenate(([last], closes[:-1]))
        highs = np.maximum(opens, closes) + last * 0.001
        lows = np.minimum(opens, closes) - last * 0.001
        return pd.DataFrame(
            {
                "open": opens,
                "high": highs,
                "low": lows,
                "close": closes,
                "volume": np.full(len(closes), 150.0),
                "amount": np.full(len(closes), 15_000.0),
            },
            index=pd.DatetimeIndex(future_timestamps),
        )


class _GeometryViolatingPredictor(_FakePredictor):
    def predict(
        self,
        frame: pd.DataFrame,
        historical_timestamps: pd.Series,
        future_timestamps: pd.Series,
        **kwargs: object,
    ) -> pd.DataFrame:
        predicted = super().predict(
            frame,
            historical_timestamps,
            future_timestamps,
            **kwargs,
        )
        # Keep all prices finite and positive but deliberately invert the wick
        # relationship.  The adapter must minimally project high/low while
        # preserving the model's open/close path.
        predicted["high"] = np.minimum(predicted["open"], predicted["close"]) - 0.01
        predicted["low"] = np.maximum(predicted["open"], predicted["close"]) + 0.01
        return predicted


class KronosAdapterTests(unittest.TestCase):
    def test_provider_auto_detection_and_explicit_provider(self) -> None:
        self.assertEqual(
            _provider_family("NeoQuasar/Kronos-mini", "auto"),
            "kronos_financial_kline",
        )
        self.assertEqual(
            _provider_family("NeoQuasar/Kronos-small", "kronos"),
            "kronos_financial_kline",
        )

    def test_official_loader_is_cpu_local_only_and_never_downloads(self) -> None:
        captured: dict[str, object] = {}

        class FakeComponent:
            def eval(self) -> None:
                captured["eval_count"] = int(captured.get("eval_count", 0)) + 1

        class FakeTokenizer:
            @classmethod
            def from_pretrained(cls, model_id: str, **kwargs: object) -> object:
                captured["tokenizer"] = (model_id, kwargs)
                return FakeComponent()

        class FakeModel:
            @classmethod
            def from_pretrained(cls, model_id: str, **kwargs: object) -> object:
                captured["model"] = (model_id, kwargs)
                return FakeComponent()

        class FakeLoadedPredictor:
            def __init__(self, model: object, tokenizer: object, **kwargs: object) -> None:
                captured["predictor"] = (model, tokenizer, kwargs)

        fake_torch = SimpleNamespace(set_num_threads=Mock())

        with TemporaryDirectory() as temporary:
            repository = _official_repository(Path(temporary))
            fake_module = SimpleNamespace(
                __file__=str(repository / "model" / "__init__.py"),
                Kronos=FakeModel,
                KronosTokenizer=FakeTokenizer,
                KronosPredictor=FakeLoadedPredictor,
            )

            def fake_import(name: str) -> object:
                if name == "model":
                    return fake_module
                if name == "torch":
                    return fake_torch
                raise ModuleNotFoundError(name)

            with patch("app.kronos_adapter.import_module", side_effect=fake_import):
                predictor, metadata = load_kronos_predictor(
                    _config(kronos_repository_path=repository)
                )

        self.assertIsInstance(predictor, FakeLoadedPredictor)
        self.assertEqual(metadata["modelId"], "NeoQuasar/Kronos-mini")
        tokenizer_id, tokenizer_kwargs = captured["tokenizer"]
        model_id, model_kwargs = captured["model"]
        self.assertEqual(tokenizer_id, "NeoQuasar/Kronos-Tokenizer-2k")
        self.assertEqual(model_id, "NeoQuasar/Kronos-mini")
        for kwargs in (tokenizer_kwargs, model_kwargs):
            self.assertTrue(kwargs["local_files_only"])
            self.assertFalse(kwargs["force_download"])
        predictor_kwargs = captured["predictor"][2]
        self.assertEqual(predictor_kwargs["device"], "cpu")
        self.assertEqual(predictor_kwargs["max_context"], 512)
        self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
        self.assertEqual(os.environ["TRANSFORMERS_OFFLINE"], "1")
        self.assertEqual(metadata["dependencySource"], str(repository.resolve()))

    def test_missing_dependency_and_checkpoint_are_actionable(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "LOCAL_FILES_ONLY_TRUE"):
            load_kronos_predictor(_config(local_files_only=False))

        with self.assertRaisesRegex(ValueError, "Kronos-mini_OR_NeoQuasar/Kronos-small"):
            load_kronos_predictor(
                _config(model_id="NeoQuasar/Kronos-base")
            )

        with self.assertRaisesRegex(
            RuntimeError,
            "KRONOS_REPOSITORY_PATH_REQUIRED_FOR_OFFICIAL_SOURCE_VERIFICATION",
        ):
            load_kronos_predictor(_config())

        class MissingCheckpoint:
            @classmethod
            def from_pretrained(cls, *args: object, **kwargs: object) -> object:
                raise FileNotFoundError("not cached")

        fake_torch = SimpleNamespace(set_num_threads=Mock())
        with TemporaryDirectory() as temporary:
            repository = _official_repository(Path(temporary))
            fake_module = SimpleNamespace(
                __file__=str(repository / "model" / "__init__.py"),
                Kronos=MissingCheckpoint,
                KronosTokenizer=MissingCheckpoint,
                KronosPredictor=object,
            )
            with patch(
                "app.kronos_adapter.import_module",
                side_effect=lambda name: fake_module if name == "model" else fake_torch,
            ):
                with self.assertRaisesRegex(
                    RuntimeError,
                    "KRONOS_CHECKPOINT_UNAVAILABLE.*LOCAL_ONLY",
                ):
                    load_kronos_predictor(
                        _config(kronos_repository_path=repository)
                    )

    def test_forecast_batch_records_empirical_paths_and_fast_profit_audit(self) -> None:
        predictor = _FakePredictor()
        environment = {
            "FOUNDATION_MODEL_PROVIDER": "kronos",
            "FOUNDATION_MODEL_ID": "NeoQuasar/Kronos-mini",
            "FOUNDATION_MODEL_LOCAL_FILES_ONLY": "true",
            "KRONOS_SAMPLE_PATHS": "5",
        }
        checkpoint = {
            "modelId": "NeoQuasar/Kronos-mini",
            "tokenizerId": "NeoQuasar/Kronos-Tokenizer-2k",
            "parameterCountLabel": "4.1M",
            "parameterCount": 4_100_000,
            "dependencySource": "fake_official_module",
        }
        with (
            patch.dict(os.environ, environment, clear=False),
            patch(
                "app.kronos_adapter.load_kronos_predictor",
                return_value=(predictor, checkpoint),
            ),
        ):
            result = forecast_batch(
                {"predictionLength": 4, "series": [_series()]}
            )

        self.assertEqual(result["modelFamily"], "kronos_financial_kline")
        self.assertEqual(result["license"], "MIT")
        self.assertTrue(result["researchOnly"])
        self.assertTrue(result["shadowOnly"])
        self.assertFalse(result["executionAllowed"])
        forecast = result["results"][0]
        self.assertEqual(forecast["prediction"], 1)
        self.assertEqual(
            forecast["probabilityMethod"],
            "empirical_independent_sampled_ohlc_paths",
        )
        self.assertAlmostEqual(forecast["probabilities"]["1"], 0.6)
        self.assertEqual(forecast["pathDistribution"]["validPathCount"], 5)
        self.assertEqual(forecast["pathDistribution"]["projectedOhlcPathCount"], 0)
        self.assertEqual(forecast["volumeSemantics"], "broker_tick_volume")
        self.assertEqual(
            forecast["fastProfitAudit"]["contractVersion"],
            KRONOS_FAST_PROFIT_CONTRACT_VERSION,
        )
        self.assertFalse(forecast["fastProfitAudit"]["executionAllowed"])
        self.assertEqual(predictor.last_kwargs["sample_count"], 1)
        self.assertFalse(predictor.last_kwargs["verbose"])

    def test_positive_kronos_paths_are_projected_to_auditable_ohlc_geometry(self) -> None:
        predictor = _GeometryViolatingPredictor()
        environment = {
            "FOUNDATION_MODEL_PROVIDER": "kronos",
            "FOUNDATION_MODEL_ID": "NeoQuasar/Kronos-mini",
            "FOUNDATION_MODEL_LOCAL_FILES_ONLY": "true",
            "KRONOS_SAMPLE_PATHS": "5",
        }
        checkpoint = {
            "modelId": "NeoQuasar/Kronos-mini",
            "tokenizerId": "NeoQuasar/Kronos-Tokenizer-2k",
            "parameterCountLabel": "4.1M",
            "parameterCount": 4_100_000,
            "dependencySource": "fake_official_module",
        }
        with (
            patch.dict(os.environ, environment, clear=False),
            patch(
                "app.kronos_adapter.load_kronos_predictor",
                return_value=(predictor, checkpoint),
            ),
        ):
            result = forecast_batch(
                {"predictionLength": 4, "series": [_series()]}
            )

        distribution = result["results"][0]["pathDistribution"]
        self.assertEqual(distribution["validPathCount"], 5)
        self.assertEqual(distribution["projectedOhlcPathCount"], 5)
        self.assertEqual(distribution["rejectedInvalidOhlcPathCount"], 0)
        self.assertEqual(
            distribution["ohlcConsistencyPolicy"]["version"],
            KRONOS_OHLC_PROJECTION_CONTRACT_VERSION,
        )
        self.assertFalse(
            distribution["ohlcConsistencyPolicy"]["openCloseChanged"]
        )

    def test_causal_contract_context_and_horizon_are_fail_closed(self) -> None:
        missing_contract = _series()
        missing_contract.pop("marketDataContract")
        with self.assertRaisesRegex(ValueError, "CAUSAL_OHLCV_CONTRACT"):
            prepare_kronos_series(missing_contract, 4)

        with self.assertRaisesRegex(ValueError, "BETWEEN_1_AND_16"):
            prepare_kronos_series(_series(prediction_length=17), 17)

        with self.assertRaisesRegex(ValueError, "BETWEEN_64_AND_512"):
            prepare_kronos_series(_series(context_length=513), 4)


if __name__ == "__main__":
    unittest.main()
