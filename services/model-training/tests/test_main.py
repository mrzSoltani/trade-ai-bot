import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi import HTTPException

from app.main import (
    _completed_results,
    _assert_training_memory_budget,
    _cleanup_training_resources,
    _internal_error_detail,
    settings,
    training_lock,
    train_model,
)
from app.schemas import TrainRequest, TrainResult
from app.train import _validate_and_order
from app.unified_contract import (
    UNIFIED_EVENT_FEATURE_COUNT,
    UNIFIED_EVENT_SIDECAR_FEATURE_COUNT,
    UNIFIED_EVENT_STATE_VERSION,
    UNIFIED_IDENTITY_FEATURE_NAMES,
    UNIFIED_SYMBOL_AWARE_FEATURE_COUNT,
    expected_identity,
)


def _opportunity_features(symbol: str, count: int) -> tuple[list[str], list[list[float]]]:
    identity_offset = (
        UNIFIED_SYMBOL_AWARE_FEATURE_COUNT - len(UNIFIED_IDENTITY_FEATURE_NAMES)
    )
    names = (
        [f"feature_{index}" for index in range(identity_offset)]
        + list(UNIFIED_IDENTITY_FEATURE_NAMES)
        + [f"sidecar_{index}" for index in range(UNIFIED_EVENT_SIDECAR_FEATURE_COUNT)]
    )
    row = (
        [0.0] * identity_offset
        + list(expected_identity(symbol))
        + [0.0] * UNIFIED_EVENT_SIDECAR_FEATURE_COUNT
    )
    assert len(names) == UNIFIED_EVENT_FEATURE_COUNT
    return names, [list(row) for _ in range(count)]


def _request() -> TrainRequest:
    return TrainRequest(
        run_id="endpoint-error-test",
        model_type="unified_market_5m",
        features=[[0.1]],
        labels=[1],
    )


class TrainingEndpointErrorTests(unittest.TestCase):
    def setUp(self) -> None:
        self._minimum_memory = settings.model_min_available_memory_mb
        # Endpoint error tests exercise HTTP handling, not host capacity.
        settings.model_min_available_memory_mb = 0

    def tearDown(self) -> None:
        settings.model_min_available_memory_mb = self._minimum_memory
        _completed_results.clear()

    def test_opportunity_stage_has_an_explicit_binary_model_contract(self) -> None:
        feature_names, features = _opportunity_features("EURUSD", 2)
        request = TrainRequest(
            run_id="opportunity-stage-contract",
            model_type="unified_opportunity_5m",
            algorithm="lightgbm",
            features=features,
            labels=[0, 1],
            symbols=["EURUSD", "EURUSD"],
            training_symbol="EURUSD",
            feature_names=feature_names,
            state_version=UNIFIED_EVENT_STATE_VERSION,
            feature_set_version=UNIFIED_EVENT_STATE_VERSION,
            label_contract={
                "targetKind": "binary_cost_aware_fast_impulse",
                "directionAuthority": False,
                "researchOnly": True,
                "executionAllowed": False,
            },
        )

        self.assertEqual(request.model_type, "unified_opportunity_5m")
        self.assertEqual(request.labels, [0, 1])
        self.assertFalse(request.label_contract["directionAuthority"])

    def test_fit_and_evaluation_weights_are_distinct_validated_contracts(self) -> None:
        feature_names, features = _opportunity_features("EURUSD", 4)
        request = TrainRequest(
            run_id="separate-fit-evaluation-weights",
            model_type="unified_opportunity_5m",
            algorithm="lightgbm",
            features=features,
            labels=[0, 1, 0, 1],
            symbols=["EURUSD"] * 4,
            training_symbol="EURUSD",
            feature_names=feature_names,
            state_version=UNIFIED_EVENT_STATE_VERSION,
            feature_set_version=UNIFIED_EVENT_STATE_VERSION,
            label_contract={"horizonMinutes": 5},
            sample_weights=[1.2, 0.8, 1.2, 0.8],
            evaluation_sample_weights=[1.0, 1.0, 0.5, 0.5],
        )
        dataset = _validate_and_order(request)
        self.assertEqual(dataset.sample_weights.tolist(), [1.2, 0.8, 1.2, 0.8])
        self.assertEqual(
            dataset.evaluation_sample_weights.tolist(),
            [1.0, 1.0, 0.5, 0.5],
        )

        invalid = request.model_copy(
            update={"evaluation_sample_weights": [1.0, 0.0, 1.0, 1.0]}
        )
        with self.assertRaisesRegex(
            ValueError,
            "EVALUATION_SAMPLE_WEIGHTS_MUST_BE_POSITIVE_AND_FINITE",
        ):
            _validate_and_order(invalid)

    @patch("app.main._available_memory_mb", return_value=128)
    @patch("app.main.settings")
    def test_memory_guard_rejects_new_fit_before_importing_trainer(
        self,
        settings,
        available_memory,
    ) -> None:
        settings.model_min_available_memory_mb = 768
        with self.assertRaises(HTTPException) as raised:
            _assert_training_memory_budget()
        self.assertEqual(raised.exception.status_code, 503)
        self.assertEqual(
            raised.exception.detail,
            "TRAINING_RESOURCE_GUARD:AVAILABLE_MEMORY_128MB_BELOW_768MB",
        )

    @patch("app.main._available_memory_mb", return_value=300)
    @patch("app.main.settings")
    def test_lightgbm_uses_its_bounded_tabular_memory_floor(
        self,
        settings,
        available_memory,
    ) -> None:
        settings.model_min_available_memory_mb = 768
        settings.model_lightgbm_min_available_memory_mb = 256

        _assert_training_memory_budget("lightgbm")

        available_memory.assert_called_once()

    def test_internal_error_detail_exposes_type_but_not_message(self) -> None:
        error = AttributeError("password=do-not-return")

        detail = _internal_error_detail(error)

        self.assertEqual(detail, "TRAINING_INTERNAL_ERROR:ATTRIBUTE_ERROR")
        self.assertNotIn("password", detail)
        self.assertNotIn("do-not-return", detail)

    @patch("app.main.logger")
    @patch("app.train.train")
    def test_unhandled_training_error_is_safe_and_logged(
        self,
        train,
        logger,
    ) -> None:
        train.side_effect = RuntimeError("api_key=do-not-return")

        with self.assertRaises(HTTPException) as raised:
            train_model(_request())

        self.assertEqual(raised.exception.status_code, 500)
        self.assertEqual(
            raised.exception.detail,
            "TRAINING_INTERNAL_ERROR:RUNTIME_ERROR",
        )
        self.assertNotIn("api_key", str(raised.exception.detail))
        logger.exception.assert_called_once()

    @patch("app.main.logger")
    @patch("app.train.train")
    def test_value_error_remains_a_422_validation_error(
        self,
        train,
        logger,
    ) -> None:
        train.side_effect = ValueError("FEATURE_LABEL_LENGTH_MISMATCH")

        with self.assertRaises(HTTPException) as raised:
            train_model(_request())

        self.assertEqual(raised.exception.status_code, 422)
        self.assertEqual(
            raised.exception.detail,
            "FEATURE_LABEL_LENGTH_MISMATCH",
        )
        logger.exception.assert_not_called()
        self.assertFalse(training_lock.locked())

    @patch("app.main.logger")
    @patch("app.train.train")
    def test_http_exception_is_preserved(
        self,
        train,
        logger,
    ) -> None:
        train.side_effect = HTTPException(
            status_code=409,
            detail="UPSTREAM_TRAINING_CONFLICT",
        )

        with self.assertRaises(HTTPException) as raised:
            train_model(_request())

        self.assertEqual(raised.exception.status_code, 409)
        self.assertEqual(raised.exception.detail, "UPSTREAM_TRAINING_CONFLICT")
        logger.exception.assert_not_called()
        self.assertFalse(training_lock.locked())

    @patch("app.train.train")
    def test_completed_run_is_replayed_without_training_again(self, train) -> None:
        cached = TrainResult(
            run_id="endpoint-error-test",
            model_version="cached-version",
            status="rejected",
            metrics={"quality_gate_passed": 0.0},
            metadata={"quality_gate": {"reasons": ["CACHED_RESULT"]}},
        )
        _completed_results[cached.run_id] = cached

        result = train_model(_request())

        self.assertEqual(result.model_version, "cached-version")
        self.assertEqual(result.status, "rejected")
        train.assert_not_called()

    @patch("app.main._cleanup_training_resources")
    @patch("app.train.train")
    def test_cleanup_runs_before_lock_release_after_validation_error(
        self,
        train,
        cleanup,
    ) -> None:
        train.side_effect = ValueError("WALK_FORWARD_TRAINING_SPLIT_MISSING_LABEL_CLASS")
        cleanup.side_effect = lambda: self.assertTrue(training_lock.locked())

        with self.assertRaises(HTTPException):
            train_model(_request())

        cleanup.assert_called_once_with()
        self.assertFalse(training_lock.locked())

    @patch("app.main._cleanup_training_resources")
    @patch("app.main.MongoRunLogger")
    @patch("app.train.train")
    def test_cleanup_runs_after_successful_training(
        self,
        train,
        run_logger,
        cleanup,
    ) -> None:
        train.return_value = TrainResult(
            run_id="endpoint-error-test",
            model_version="trained-version",
            status="rejected",
            metrics={"quality_gate_passed": 0.0},
            metadata={"quality_gate": {"reasons": ["TEST"]}},
        )
        run_logger.return_value.load_completed_result.return_value = None

        result = train_model(_request())

        self.assertEqual(result.model_version, "trained-version")
        cleanup.assert_called_once_with()
        run_logger.return_value.save.assert_called_once()
        self.assertFalse(training_lock.locked())

    @patch("app.main._cleanup_training_resources")
    @patch("app.main.MongoRunLogger")
    @patch("app.train.train")
    def test_partial_chunk_releases_lock_without_registry_or_completion_cache(
        self,
        train,
        run_logger,
        cleanup,
    ) -> None:
        train.return_value = TrainResult(
            run_id="endpoint-error-test",
            model_version="",
            status="partial",
            algorithm="patchtst",
            metrics={"walk_forward_chunk_progress": 0.0625},
            metadata={
                "training_chunk": {
                    "checkpointed": True,
                    "partial_model_persisted": False,
                }
            },
        )
        run_logger.return_value.load_completed_result.return_value = None

        result = train_model(_request())

        self.assertEqual(result.status, "partial")
        self.assertEqual(result.model_version, "")
        run_logger.return_value.save.assert_not_called()
        self.assertNotIn(result.run_id, _completed_results)
        cleanup.assert_called_once_with()
        self.assertFalse(training_lock.locked())


class TrainingResourceCleanupTests(unittest.TestCase):
    @patch("app.main.gc.collect")
    @patch.dict("app.main.sys.modules", {"torch": None})
    def test_cleanup_does_not_import_torch(self, collect) -> None:
        _cleanup_training_resources()

        collect.assert_called_once_with()

    @patch("app.main.gc.collect")
    def test_cleanup_collects_and_clears_loaded_torch_cuda_cache(
        self,
        collect,
    ) -> None:
        empty_cache = Mock()
        loaded_torch = SimpleNamespace(
            cuda=SimpleNamespace(empty_cache=empty_cache)
        )

        with patch.dict("app.main.sys.modules", {"torch": loaded_torch}):
            _cleanup_training_resources()

        collect.assert_called_once_with()
        empty_cache.assert_called_once_with()

    @patch("app.main.logger")
    @patch("app.main.gc.collect")
    def test_cleanup_failure_is_logged_without_raising(
        self,
        collect,
        logger,
    ) -> None:
        collect.side_effect = RuntimeError("cleanup failure")
        empty_cache = Mock(side_effect=RuntimeError("cuda cleanup failure"))
        loaded_torch = SimpleNamespace(
            cuda=SimpleNamespace(empty_cache=empty_cache)
        )

        with patch.dict("app.main.sys.modules", {"torch": loaded_torch}):
            _cleanup_training_resources()

        self.assertEqual(logger.warning.call_count, 2)


if __name__ == "__main__":
    unittest.main()
