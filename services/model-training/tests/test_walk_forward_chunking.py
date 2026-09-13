import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np

from app.config import Settings
from app.schemas import TrainRequest
from app.train import (
    Dataset,
    EvaluationTrace,
    WALK_FORWARD_CHUNK_CONTRACT,
    _load_walk_forward_chunk_checkpoint,
    _walk_forward_chunk_checkpoint_path,
    _walk_forward_chunk_cursor_disposition,
    _walk_forward_configuration_fingerprint,
    _walk_forward_dataset_fingerprint,
    _walk_forward_split_fingerprint,
    _write_walk_forward_chunk_checkpoint,
    train,
)
from app.walk_forward import IndexWindow, WalkForwardFold, WalkForwardPlan


class _ChunkSettings:
    def __init__(self, artifacts_path: Path, *, epochs: int = 10) -> None:
        self.artifacts_path = artifacts_path
        self.epochs = epochs

    def model_dump(self, *, mode: str) -> dict[str, object]:
        self.assert_json_mode(mode)
        return {
            "model_patchtst_epochs": self.epochs,
            "model_patchtst_batch_size": 128,
            # Unrelated service configuration is deliberately not part of the
            # model/config fingerprint.
            "mongo_uri": "mongodb://not-persisted-in-checkpoint",
        }

    @staticmethod
    def assert_json_mode(mode: str) -> None:
        if mode != "json":
            raise AssertionError("EXPECTED_JSON_MODE")


def _request() -> TrainRequest:
    return TrainRequest(
        run_id="patchtst-bundle-eurusd-5m",
        bundle_id="patchtst-bundle-eurusd",
        model_type="unified_market_5m",
        algorithm="patchtst",
        training_symbol="EURUSD",
        features=[[0.1], [0.2]],
        labels=[-1, 1],
        timestamps=[
            "2026-08-01T00:00:00+00:00",
            "2026-08-01T00:01:00+00:00",
        ],
        symbols=["EURUSD", "EURUSD"],
        feature_names=["return_1m"],
        dataset_version="dataset-v1",
        dataset_manifest_id="manifest-v1",
        walk_forward_folds=1,
        walk_forward_seeds=[42, 104_771],
        walk_forward_chunk_size=1,
        walk_forward_chunk_index=0,
    )


def _dataset() -> Dataset:
    timestamps = [
        f"2026-08-01T00:{index:02d}:00+00:00"
        for index in range(12)
    ]
    return Dataset(
        features=np.arange(24, dtype=np.float64).reshape(12, 2),
        labels=np.asarray([-1, 0, 1] * 4, dtype=np.int64),
        encoded_labels=np.asarray([0, 1, 2] * 4, dtype=np.int64),
        label_classes=np.asarray([-1, 0, 1], dtype=np.int64),
        timestamps=timestamps,
        symbols=["EURUSD"] * 12,
        returns=np.linspace(-0.01, 0.01, 12),
        transaction_costs=np.full(12, 0.0001),
        feature_names=["return_1m", "spread"],
        returns_long=np.linspace(-0.01, 0.01, 12),
        returns_short=np.linspace(0.01, -0.01, 12),
        holding_period_minutes=5,
        sequence_window_ids=[f"window-{index}" for index in range(12)],
        sequence_available_times=timestamps,
        input_contract={"kind": "causal_sequence", "sequence_length": 64},
        training_symbol="EURUSD",
    )


def _plan() -> WalkForwardPlan:
    return WalkForwardPlan(
        folds=(WalkForwardFold(
            index=0,
            train=IndexWindow(0, 3),
            purge=IndexWindow(3, 4),
            calibration=IndexWindow(4, 6),
            embargo=IndexWindow(6, 7),
            validation=IndexWindow(7, 9),
        ),),
        development=IndexWindow(0, 9),
        final_training=IndexWindow(0, 9),
        holdout_purge=IndexWindow(9, 10),
        holdout_embargo=IndexWindow(10, 11),
        locked_holdout=IndexWindow(11, 12),
        timestamp_group_count=12,
        purge_groups=1,
        embargo_groups=1,
        window_mode="expanding",
    )


class WalkForwardChunkCheckpointTests(unittest.TestCase):
    def test_lost_response_cursor_replays_without_consuming_next_unit(self) -> None:
        self.assertEqual(
            _walk_forward_chunk_cursor_disposition(0, 1),
            "replay",
        )
        self.assertEqual(
            _walk_forward_chunk_cursor_disposition(1, 1),
            "advance",
        )
        with self.assertRaisesRegex(
            ValueError,
            "WALK_FORWARD_CHUNK_INDEX_AHEAD_OF_CHECKPOINT",
        ):
            _walk_forward_chunk_cursor_disposition(2, 1)

    def _state(
        self,
        request: TrainRequest,
        dataset: Dataset,
        settings: _ChunkSettings,
        plan: WalkForwardPlan,
        seeds: list[int],
    ) -> tuple[dict[str, object], dict[str, str]]:
        fingerprints = {
            "dataset_fingerprint": _walk_forward_dataset_fingerprint(dataset),
            "configuration_fingerprint": (
                _walk_forward_configuration_fingerprint(request, settings)
            ),
            "split_fingerprint": _walk_forward_split_fingerprint(plan, seeds),
        }
        trace = EvaluationTrace(
            sample_indices=np.asarray([7, 8], dtype=np.int64),
            predicted_encoded=np.asarray([0, 2], dtype=np.int64),
            probabilities=np.asarray(
                [[0.7, 0.2, 0.1], [0.1, 0.2, 0.7]],
                dtype=np.float64,
            ),
            model_classes=np.asarray([0, 1, 2], dtype=np.int64),
        )
        state: dict[str, object] = {
            "schema_version": WALK_FORWARD_CHUNK_CONTRACT,
            "run_id": request.run_id,
            "algorithm": request.algorithm,
            "model_type": request.model_type,
            "training_symbol": dataset.training_symbol,
            **fingerprints,
            "seeds": seeds,
            "completed_evaluations": 1,
            "records": [{
                "fold": 0,
                "seed": seeds[0],
                "decision_threshold": 0.2,
                "threshold_search": {"score": 0.1},
                "metrics": {"validation_balanced_accuracy": 0.5},
            }],
            "feature_importance_records": [],
            "temporal_reasoning_records": [{
                "fold": 0,
                "seed": seeds[0],
                "association": np.zeros(2),
                "metrics": {"validation_balanced_accuracy": 0.5},
            }],
            "thresholds": [0.2],
            "oos_traces_by_seed": {
                seeds[0]: [trace],
                seeds[1]: [],
            },
        }
        return state, fingerprints

    def test_retry_reloads_exact_atomic_evidence_without_advancing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings = _ChunkSettings(Path(directory))
            request = _request()
            dataset = _dataset()
            plan = _plan()
            seeds = list(request.walk_forward_seeds or [])
            state, fingerprints = self._state(
                request,
                dataset,
                settings,
                plan,
                seeds,
            )

            _write_walk_forward_chunk_checkpoint(request, settings, state)
            first = _load_walk_forward_chunk_checkpoint(
                request,
                dataset,
                settings,
                plan,
                seeds,
                **fingerprints,
            )
            second = _load_walk_forward_chunk_checkpoint(
                request,
                dataset,
                settings,
                plan,
                seeds,
                **fingerprints,
            )

            self.assertIsNotNone(first)
            self.assertIsNotNone(second)
            assert first is not None and second is not None
            self.assertEqual(first["completed_evaluations"], 1)
            self.assertEqual(second["completed_evaluations"], 1)
            self.assertEqual(len(second["records"]), 1)

    def test_dataset_or_configuration_drift_resets_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings = _ChunkSettings(Path(directory))
            request = _request()
            dataset = _dataset()
            plan = _plan()
            seeds = list(request.walk_forward_seeds or [])
            state, fingerprints = self._state(
                request,
                dataset,
                settings,
                plan,
                seeds,
            )
            _write_walk_forward_chunk_checkpoint(request, settings, state)
            path = _walk_forward_chunk_checkpoint_path(request, settings)

            changed = Dataset(
                **{
                    **dataset.__dict__,
                    "features": dataset.features + 1.0,
                }
            )
            drifted = dict(fingerprints)
            drifted["dataset_fingerprint"] = (
                _walk_forward_dataset_fingerprint(changed)
            )
            loaded = _load_walk_forward_chunk_checkpoint(
                request,
                changed,
                settings,
                plan,
                seeds,
                **drifted,
            )
            self.assertIsNone(loaded)
            self.assertFalse(path.exists())

            _write_walk_forward_chunk_checkpoint(request, settings, state)
            settings.epochs = 11
            drifted = dict(fingerprints)
            drifted["configuration_fingerprint"] = (
                _walk_forward_configuration_fingerprint(request, settings)
            )
            loaded = _load_walk_forward_chunk_checkpoint(
                request,
                dataset,
                settings,
                plan,
                seeds,
                **drifted,
            )
            self.assertIsNone(loaded)
            self.assertFalse(path.exists())

            _write_walk_forward_chunk_checkpoint(request, settings, state)
            changed_plan = WalkForwardPlan(
                **{
                    **plan.__dict__,
                    "window_mode": "rolling",
                }
            )
            drifted = dict(fingerprints)
            drifted["split_fingerprint"] = (
                _walk_forward_split_fingerprint(changed_plan, seeds)
            )
            loaded = _load_walk_forward_chunk_checkpoint(
                request,
                dataset,
                settings,
                changed_plan,
                seeds,
                **drifted,
            )
            self.assertIsNone(loaded)
            self.assertFalse(path.exists())

    def test_truncated_crash_checkpoint_is_deleted_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings = _ChunkSettings(Path(directory))
            request = _request()
            dataset = _dataset()
            plan = _plan()
            seeds = list(request.walk_forward_seeds or [])
            _, fingerprints = self._state(
                request,
                dataset,
                settings,
                plan,
                seeds,
            )
            path = _walk_forward_chunk_checkpoint_path(request, settings)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"partial-joblib-after-crash")

            loaded = _load_walk_forward_chunk_checkpoint(
                request,
                dataset,
                settings,
                plan,
                seeds,
                **fingerprints,
            )

            self.assertIsNone(loaded)
            self.assertFalse(path.exists())

    def test_chunked_and_single_request_evidence_and_final_model_match(self) -> None:
        count = 180
        timestamps = [
            f"2026-01-01T{index // 60:02d}:{index % 60:02d}:00+00:00"
            for index in range(count)
        ]
        features = [
            [float(np.sin(index / 7)), float(index % 5)]
            for index in range(count)
        ]
        labels = [(-1, 0, 1)[index % 3] for index in range(count)]
        returns = [
            0.001 if label == 1 else -0.001 if label == -1 else 0.0
            for label in labels
        ]

        def request(run_id: str, *, cursor: int | None) -> TrainRequest:
            return TrainRequest(
                run_id=run_id,
                model_type="technical_direction_model",
                algorithm="logistic_regression",
                features=features,
                labels=labels,
                timestamps=timestamps,
                symbols=["EURUSD"] * count,
                returns=returns,
                transaction_costs=[0.00001] * count,
                feature_names=["x", "cycle"],
                validation_mode="purged_walk_forward",
                walk_forward_folds=2,
                walk_forward_seeds=[7, 11],
                purge_bars=2,
                embargo_bars=1,
                locked_holdout_fraction=0.15,
                transaction_cost_bps=0,
                **(
                    {
                        "walk_forward_chunk_size": 1,
                        "walk_forward_chunk_index": cursor,
                    }
                    if cursor is not None
                    else {}
                ),
            )

        def settings(directory: str) -> Settings:
            return Settings(
                model_artifacts_dir=directory,
                model_min_training_samples=50,
                model_walk_forward_folds=2,
                model_walk_forward_min_seeds=2,
                model_min_validation_active_trades=1,
                model_min_test_active_trades=1,
                model_require_positive_validation_return=False,
                model_require_positive_test_return=False,
                model_min_test_roc_auc=0.0,
                model_min_validation_directional_hit_rate=0.0,
                model_min_test_directional_hit_rate=0.0,
                model_min_test_sharpe=-100.0,
                model_min_stress_test_return=-1.0,
                model_require_outperform_trend_baseline=False,
            )

        with tempfile.TemporaryDirectory() as baseline_directory, (
            tempfile.TemporaryDirectory()
        ) as chunk_directory:
            baseline = train(
                request("walk-forward-unchunked", cursor=None),
                settings(baseline_directory),
            )
            chunk_settings = settings(chunk_directory)
            cursor = 0
            partials = []
            while True:
                result = train(
                    request("walk-forward-chunked", cursor=cursor),
                    chunk_settings,
                )
                if result.status != "partial":
                    chunked = result
                    break
                partials.append(result)
                self.assertEqual(result.model_version, "")
                self.assertIsNone(result.artifact_path)
                self.assertFalse(
                    result.metadata["training_chunk"][
                        "partial_model_persisted"
                    ]
                )
                cursor = int(
                    result.metrics[
                        "walk_forward_completed_evaluation_count"
                    ]
                )

            self.assertEqual(len(partials), 4)
            self.assertFalse(
                _walk_forward_chunk_checkpoint_path(
                    request("walk-forward-chunked", cursor=cursor),
                    chunk_settings,
                ).exists()
            )
            baseline_artifact = joblib.load(baseline.artifact_path)
            chunked_artifact = joblib.load(chunked.artifact_path)

        self.assertEqual(chunked.status, baseline.status)
        self.assertEqual(chunked.metrics, baseline.metrics)
        self.assertEqual(
            chunked.metadata["quality_gate"],
            baseline.metadata["quality_gate"],
        )
        self.assertEqual(
            chunked.metadata["evaluation"],
            baseline.metadata["evaluation"],
        )
        np.testing.assert_allclose(
            chunked_artifact["model"].named_steps["scale"].mean_,
            baseline_artifact["model"].named_steps["scale"].mean_,
        )
        np.testing.assert_allclose(
            chunked_artifact["model"].named_steps["classifier"].coef_,
            baseline_artifact["model"].named_steps["classifier"].coef_,
        )


if __name__ == "__main__":
    unittest.main()
