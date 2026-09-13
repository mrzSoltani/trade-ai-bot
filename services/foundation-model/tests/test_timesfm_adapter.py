import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from app.forecast import (
    DEFAULT_QUANTILES,
    TIMESFM_2P5_CHECKPOINT,
    ForecastConfig,
    _load_timesfm_pipeline,
    _normalize_timesfm_outputs,
    _prepare_timesfm_covariates,
    _provider_family,
    forecast_batch,
)


def _config(*, revision: str | None = None) -> ForecastConfig:
    return ForecastConfig(
        provider="timesfm",
        model_id=TIMESFM_2P5_CHECKPOINT,
        cache_dir=Path(".").resolve(),
        local_files_only=True,
        min_direction_probability=0.55,
        minimum_edge_return=0.00005,
        torch_threads=1,
        revision=revision,
    )


def _timesfm_outputs(
    contexts: list[np.ndarray],
    horizon: int,
) -> tuple[np.ndarray, np.ndarray]:
    points = np.empty((len(contexts), horizon), dtype=np.float64)
    full = np.empty((len(contexts), horizon, 10), dtype=np.float64)
    offsets = np.asarray(
        [-0.0010, -0.0008, -0.0006, -0.0004, 0.0, 0.0004, 0.0006, 0.0008, 0.0010],
        dtype=np.float64,
    )
    for index, context in enumerate(contexts):
        last_value = float(context[-1])
        points[index, :] = last_value
        full[index, :, 0] = last_value + 0.0002
        full[index, :, 1:] = last_value + offsets
    return points, full


class _FakePipeline:
    torch_compile = False

    def __init__(self) -> None:
        self.model = SimpleNamespace(device="cpu")
        self.forecast_calls = 0
        self.covariate_calls = 0

    def forecast(
        self,
        *,
        horizon: int,
        inputs: list[np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray]:
        self.forecast_calls += 1
        return _timesfm_outputs(inputs, horizon)

    def forecast_with_covariates(
        self,
        *,
        inputs: list[np.ndarray],
        **kwargs: object,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        self.covariate_calls += 1
        dynamic = kwargs["dynamic_numerical_covariates"]
        assert isinstance(dynamic, dict)
        horizon = len(next(iter(dynamic.values()))[0]) - len(inputs[0])
        point, quantiles = _timesfm_outputs(inputs, horizon)
        return list(point), list(quantiles)


class TimesFmAdapterTests(unittest.TestCase):
    def test_provider_selection_preserves_chronos_and_recognizes_timesfm(self) -> None:
        self.assertEqual(
            _provider_family("amazon/chronos-bolt-tiny", "auto"),
            "chronos_bolt",
        )
        self.assertEqual(
            _provider_family("amazon/chronos-2", "chronos"),
            "chronos_2",
        )
        self.assertEqual(
            _provider_family(TIMESFM_2P5_CHECKPOINT, "auto"),
            "timesfm_2_5",
        )
        self.assertEqual(
            _provider_family("D:/models/custom-checkpoint", "timesfm"),
            "timesfm_2_5",
        )

    def test_timesfm_output_channel_zero_is_mean_not_q10(self) -> None:
        point = np.ones((2, 4), dtype=np.float32)
        full = np.zeros((2, 4, 10), dtype=np.float32)
        full[:, :, 0] = 7.0
        for index in range(1, 10):
            full[:, :, index] = float(index)

        quantiles, mean = _normalize_timesfm_outputs(
            point,
            full,
            expected_batch=2,
            prediction_length=3,
        )

        self.assertEqual(quantiles.shape, (2, 3, 9))
        self.assertEqual(mean.shape, (2, 3))
        np.testing.assert_allclose(mean, 7.0)
        np.testing.assert_allclose(quantiles[:, :, 0], 1.0)
        np.testing.assert_allclose(quantiles[:, :, -1], 9.0)

    def test_missing_optional_package_has_actionable_error(self) -> None:
        with patch(
            "app.forecast.import_module",
            side_effect=ModuleNotFoundError("No module named 'timesfm'"),
        ):
            with self.assertRaisesRegex(
                RuntimeError,
                "requirements-timesfm.txt",
            ):
                _load_timesfm_pipeline(
                    _config(),
                    enable_covariates=False,
                    batch_size=1,
                )

    def test_missing_local_checkpoint_has_actionable_error_and_no_download(self) -> None:
        class FakeModelClass:
            @classmethod
            def from_pretrained(cls, *args: object, **kwargs: object) -> object:
                self.assertTrue(kwargs["local_files_only"])
                self.assertFalse(kwargs["force_download"])
                raise FileNotFoundError("model.safetensors")

        fake_timesfm = SimpleNamespace(
            TimesFM_2p5_200M_torch=FakeModelClass,
            ForecastConfig=object,
        )
        fake_torch = SimpleNamespace(set_num_threads=Mock())

        def fake_import(name: str) -> object:
            return fake_timesfm if name == "timesfm" else fake_torch

        with patch("app.forecast.import_module", side_effect=fake_import):
            with self.assertRaisesRegex(
                RuntimeError,
                "TIMESFM_CHECKPOINT_UNAVAILABLE.*LOCAL_ONLY",
            ):
                _load_timesfm_pipeline(
                    _config(),
                    enable_covariates=False,
                    batch_size=1,
                )

    def test_loader_compiles_offline_pytorch_adapter_with_truthful_flags(self) -> None:
        captured: dict[str, object] = {}
        revision = "a" * 40

        class FakeForecastConfig:
            def __init__(self, **kwargs: object) -> None:
                captured["compile_config"] = kwargs

        class LoadedPipeline:
            torch_compile = False

            def compile(self, config: object) -> None:
                captured["compiled_with"] = config

        loaded_pipeline = LoadedPipeline()

        class FakeModelClass:
            @classmethod
            def from_pretrained(cls, *args: object, **kwargs: object) -> object:
                captured["model_args"] = args
                captured["model_kwargs"] = kwargs
                return loaded_pipeline

        fake_timesfm = SimpleNamespace(
            TimesFM_2p5_200M_torch=FakeModelClass,
            ForecastConfig=FakeForecastConfig,
        )
        fake_torch = SimpleNamespace(set_num_threads=Mock())

        def fake_import(name: str) -> object:
            return fake_timesfm if name == "timesfm" else fake_torch

        with patch("app.forecast.import_module", side_effect=fake_import):
            result = _load_timesfm_pipeline(
                _config(revision=revision),
                enable_covariates=True,
                batch_size=3,
            )

        self.assertIs(result, loaded_pipeline)
        model_kwargs = captured["model_kwargs"]
        assert isinstance(model_kwargs, dict)
        self.assertTrue(model_kwargs["local_files_only"])
        self.assertFalse(model_kwargs["force_download"])
        self.assertFalse(model_kwargs["torch_compile"])
        self.assertEqual(model_kwargs["revision"], revision)
        compile_config = captured["compile_config"]
        assert isinstance(compile_config, dict)
        self.assertTrue(compile_config["use_continuous_quantile_head"])
        self.assertTrue(compile_config["fix_quantile_crossing"])
        self.assertFalse(compile_config["infer_is_positive"])
        self.assertTrue(compile_config["return_backcast"])

    def test_environment_rejects_non_commit_revision(self) -> None:
        with patch.dict(
            os.environ,
            {"FOUNDATION_MODEL_REVISION": "main/../../tampered"},
            clear=False,
        ):
            with self.assertRaisesRegex(
                ValueError,
                "FOUNDATION_MODEL_REVISION_MUST_BE_EMPTY_OR_40_HEX",
            ):
                ForecastConfig.from_environment()

    def test_unverified_covariates_fall_back_to_univariate_without_parsing(self) -> None:
        covariates, status = _prepare_timesfm_covariates(
            {"covariates": "intentionally malformed"},
            context_lengths=[64],
            prediction_length=4,
        )
        self.assertIsNone(covariates)
        self.assertFalse(status["used"])
        self.assertEqual(status["mode"], "univariate")
        self.assertEqual(
            status["fallbackReason"],
            "causal_contract_not_verified",
        )

    def test_forecast_batch_reports_real_timesfm_family_and_shadow_scope(self) -> None:
        pipeline = _FakePipeline()
        payload = {
            "predictionLength": 4,
            "series": [
                {
                    "symbol": "eurusd",
                    "timeframe": "m5",
                    "closes": np.linspace(1.08, 1.09, 64).tolist(),
                }
            ],
        }
        environment = {
            "FOUNDATION_MODEL_PROVIDER": "timesfm",
            "FOUNDATION_MODEL_ID": TIMESFM_2P5_CHECKPOINT,
            "FOUNDATION_MODEL_LOCAL_FILES_ONLY": "true",
            "FOUNDATION_MODEL_REVISION": "b" * 40,
        }
        with (
            patch.dict(os.environ, environment, clear=False),
            patch(
                "app.forecast._load_timesfm_pipeline",
                return_value=pipeline,
            ),
            patch("app.forecast._package_version", return_value="2.0.2"),
        ):
            result = forecast_batch(payload)

        self.assertEqual(result["modelFamily"], "timesfm_2_5")
        self.assertEqual(
            result["checkpointFamily"],
            "timesfm_2_5_200m_pytorch",
        )
        self.assertEqual(result["package"]["version"], "2.0.2")
        self.assertEqual(result["checkpointRevision"], "b" * 40)
        self.assertEqual(
            result["checkpointLoadPolicy"]["revision"],
            "b" * 40,
        )
        self.assertIn("b" * 40, result["modelVersion"])
        self.assertEqual(result["quantileMetadata"]["meanIndex"], 0)
        self.assertEqual(
            result["quantileMetadata"]["levels"],
            DEFAULT_QUANTILES,
        )
        self.assertTrue(result["researchOnly"])
        self.assertTrue(result["shadowOnly"])
        self.assertFalse(result["executionAllowed"])
        self.assertEqual(result["signalScope"], "shadow_forecast_only")
        self.assertFalse(result["covariatesUsed"])
        self.assertEqual(pipeline.forecast_calls, 1)
        self.assertEqual(pipeline.covariate_calls, 0)

    def test_verified_point_in_time_covariates_use_xreg(self) -> None:
        pipeline = _FakePipeline()
        closes = np.linspace(1.08, 1.09, 64).tolist()
        payload = {
            "predictionLength": 4,
            "series": [
                {
                    "symbol": "eurusd",
                    "timeframe": "m5",
                    "closes": closes,
                }
            ],
            "causalCovariateContract": {
                "version": "timesfm-xreg-causal-v1",
                "pointInTimeSafe": True,
                "futureValuesKnownAtDecisionTime": True,
                "noFutureTargetLeakage": True,
            },
            "covariates": {
                "dynamicNumerical": {
                    "scheduled_event_window": ([0.0] * 64) + ([1.0] * 4)
                },
                "staticCategorical": {"symbol_group": ["fx_major"]},
                "xregMode": "xreg + timesfm",
            },
        }
        # Batch axes are explicit even for a one-series request.
        payload["covariates"]["dynamicNumerical"]["scheduled_event_window"] = [
            payload["covariates"]["dynamicNumerical"]["scheduled_event_window"]
        ]
        environment = {
            "FOUNDATION_MODEL_PROVIDER": "timesfm",
            "FOUNDATION_MODEL_ID": TIMESFM_2P5_CHECKPOINT,
            "FOUNDATION_MODEL_LOCAL_FILES_ONLY": "true",
        }
        with (
            patch.dict(os.environ, environment, clear=False),
            patch(
                "app.forecast._load_timesfm_pipeline",
                return_value=pipeline,
            ),
        ):
            result = forecast_batch(payload)

        self.assertTrue(result["covariatesUsed"])
        self.assertTrue(result["covariateStatus"]["contractVerified"])
        self.assertEqual(result["covariateStatus"]["mode"], "timesfm_xreg")
        self.assertEqual(pipeline.forecast_calls, 0)
        self.assertEqual(pipeline.covariate_calls, 1)


if __name__ == "__main__":
    unittest.main()
