from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pymongo import ASCENDING, MongoClient

from .config import Settings
from .schemas import TrainRequest, TrainResult


def _public_validation_metric(key: str) -> bool:
    """Keep every numeric decision/promotion gate needed by operators.

    ModelVersion used to retain only validation_/test_ keys. That silently
    dropped quality_gate_passed plus the scope, selection-bias and feature
    stability evidence that now decides whether a v7 model may leave Shadow.
    TrainingRun still had the data, but the status/dashboard contract did not.
    """

    return key.startswith(
        (
            "validation_",
            "test_",
            "stress_",
            "promotion_",
            "selection_",
            "feature_stability_",
            "feature_ablation_",
            "quality_gate_",
            "per_symbol_",
        )
    )


class MongoRunLogger:
    """Persists records into the exact collections produced by Mongoose."""

    def __init__(self, settings: Settings) -> None:
        self.client = MongoClient(settings.mongo_uri, serverSelectionTimeoutMS=2_000)
        database = self.client[settings.mongo_db_name]
        # Mongoose pluralizes TrainingRun and ModelVersion this way.
        self.training_runs = database["trainingruns"]
        self.model_versions = database["modelversions"]

    def save_training_run(
        self,
        request: TrainRequest,
        result: TrainResult,
        started_at: datetime,
        finished_at: datetime,
    ) -> None:
        neural = (
            result.metadata.get("neural_challenger", {})
            if isinstance(result.metadata.get("neural_challenger"), dict)
            else {}
        )
        record = {
            "runId": result.run_id,
            "modelVersion": result.model_version,
            "modelType": request.model_type,
            "trainingSymbol": result.metadata.get("training_symbol")
            or getattr(request, "training_symbol", None),
            "startedAt": started_at,
            "finishedAt": finished_at,
            "algorithm": result.algorithm or request.algorithm,
            "status": result.status,
            "parameters": {
                "algorithm": request.algorithm,
                "sampleCount": len(request.features),
                "featureNames": request.feature_names,
                "bundleId": getattr(request, "bundle_id", None),
                "trainingSymbol": result.metadata.get("training_symbol")
                or getattr(request, "training_symbol", None),
                "stateVersion": getattr(request, "state_version", None),
                "datasetVersion": getattr(request, "dataset_version", None),
                "datasetManifestId": getattr(request, "dataset_manifest_id", None),
                "featureSetVersion": getattr(request, "feature_set_version", None),
                "costModelVersion": getattr(request, "cost_model_version", None),
                "codeCommit": getattr(request, "code_commit", None),
                "seed": getattr(request, "seed", 42),
                "labelContract": getattr(request, "label_contract", None),
                "purgeGapSamples": request.purge_gap_samples,
                "purgeBars": request.purge_bars,
                "validationMode": request.validation_mode,
                "walkForwardFolds": request.walk_forward_folds,
                "walkForwardWindow": request.walk_forward_window,
                "rollingTrainBars": request.rolling_train_bars,
                "embargoBars": request.embargo_bars,
                "lockedHoldoutFraction": request.locked_holdout_fraction,
                "walkForwardSeeds": request.walk_forward_seeds,
                "transactionCostBps": request.transaction_cost_bps,
                "perSampleTransactionCosts": request.transaction_costs is not None,
                "sequenceLength": request.sequence_length,
                "sequenceCadenceSeconds": request.sequence_cadence_seconds,
                "sequenceWindowIdsProvided": request.sequence_window_ids is not None,
                "sequenceAvailableTimesProvided": (
                    request.sequence_available_times is not None
                ),
            },
            "metrics": result.metrics,
            # Keep the response metadata needed to reconstruct a terminal
            # result after a client-side socket interruption.  The trained
            # estimator itself is never embedded here; it remains in the
            # artifact file referenced by ``artifactPath``.
            "metadata": result.metadata,
            "evaluation": result.metadata.get("evaluation", {}),
            "epochCurves": neural.get("epoch_curves", {}),
            "researchOnly": bool(result.metadata.get("research_only", False)),
            "deploymentStage": result.metadata.get(
                "deployment_stage",
                "quality_gated_candidate",
            ),
            "finalTradeDecision": False,
            "logs": [],
            "artifactPath": result.artifact_path,
            "createdAt": started_at,
            "updatedAt": finished_at,
        }
        self.training_runs.create_index(
            [("runId", ASCENDING)], unique=True, name="runId_1"
        )
        self.training_runs.update_one(
            {"runId": result.run_id}, {"$set": record}, upsert=True
        )

    def save_model_version(
        self,
        request: TrainRequest,
        result: TrainResult,
        finished_at: datetime,
    ) -> None:
        # Rejected artifacts remain research-only candidates. Persisting their
        # registry metadata makes shadow inference and tightly gated demo
        # exploration auditable; it does not promote or approve the model.
        if not result.model_version or not result.artifact_path:
            return
        metadata = result.metadata
        split = metadata.get("split", {})
        neural = (
            metadata.get("neural_challenger", {})
            if isinstance(metadata.get("neural_challenger"), dict)
            else {}
        )
        input_contract = (
            metadata.get("input_contract", {})
            if isinstance(metadata.get("input_contract"), dict)
            else {}
        )
        quality_gate = (
            metadata.get("quality_gate", {})
            if isinstance(metadata.get("quality_gate"), dict)
            else {}
        )
        quality_gate_reasons = quality_gate.get("reasons", [])
        if not isinstance(quality_gate_reasons, list):
            quality_gate_reasons = []
        record: dict[str, Any] = {
            "modelVersion": result.model_version,
            "modelType": request.model_type,
            "trainingSymbol": metadata.get("training_symbol")
            or getattr(request, "training_symbol", None),
            "algorithm": request.algorithm,
            "architecture": (
                {
                    "id": neural.get("architecture", "neural_tabm_v1"),
                    "implementation": neural.get("implementation", "TabM"),
                    "parameterCount": neural.get("parameter_count"),
                    "ensembleSize": neural.get("ensemble_size"),
                    "receptiveField": neural.get("receptive_field"),
                    "levels": neural.get("levels"),
                    "kernelSize": neural.get("kernel_size"),
                    "device": neural.get("device_used_for_training"),
                    "patchLength": neural.get("patch_length"),
                    "patchStride": neural.get("patch_stride"),
                    "patchCount": neural.get("patch_count"),
                    "dModel": neural.get("d_model"),
                    "nHeads": neural.get("n_heads"),
                    "encoderLayers": neural.get("encoder_layers"),
                    "channelIndependent": neural.get("channel_independent"),
                    "runtime": "pytorch",
                    "inputContract": input_contract
                    or {
                        "kind": "flat_numeric_state",
                        "featureCount": len(request.features[0]),
                    },
                }
                if neural
                else None
            ),
            "artifactPath": result.artifact_path,
            "artifactHash": metadata.get("artifact_hash_sha256"),
            "featureSet": request.feature_names
            or [f"feature_{index}" for index in range(len(request.features[0]))],
            "bundleId": getattr(request, "bundle_id", None),
            "stateVersion": getattr(request, "state_version", None),
            "datasetVersion": getattr(request, "dataset_version", None),
            "datasetManifestId": getattr(request, "dataset_manifest_id", None),
            "featureSetVersion": getattr(request, "feature_set_version", None),
            "costModelVersion": getattr(request, "cost_model_version", None),
            "codeCommit": getattr(request, "code_commit", None),
            "seed": getattr(request, "seed", 42),
            "hyperparameters": (
                {
                    key: neural.get(key)
                    for key in (
                        "epochs",
                        "batch_size",
                        "learning_rate",
                        "weight_decay",
                        "ensemble_size",
                        "n_blocks",
                        "d_block",
                        "dropout",
                        "class_weight",
                        "sequence_length",
                        "base_feature_count",
                        "hidden_channels",
                        "levels",
                        "kernel_size",
                        "receptive_field",
                        "patch_length",
                        "patch_stride",
                        "patch_count",
                        "d_model",
                        "n_heads",
                        "encoder_layers",
                        "feedforward_multiplier",
                        "seed",
                    )
                }
                if neural
                else {}
            ),
            "labelContract": getattr(request, "label_contract", None),
            "trainingPeriod": {
                "start": metadata.get("timestamp_start"),
                "end": metadata.get("timestamp_end"),
                "symbols": metadata.get("symbols", []),
                "trainingSymbol": metadata.get("training_symbol")
                or getattr(request, "training_symbol", None),
                "bundleId": getattr(request, "bundle_id", None),
                "split": split,
                "evaluation": metadata.get("evaluation", {}),
                "labelContract": getattr(request, "label_contract", None),
            },
            "validationMetrics": {
                key: value
                for key, value in result.metrics.items()
                if _public_validation_metric(key)
            },
            "backtestMetrics": {
                key: value
                for key, value in result.metrics.items()
                if "return_proxy" in key
                or "drawdown_proxy" in key
                or "sharpe_proxy" in key
                or "directional_hit_rate" in key
            },
            "calibrationMetrics": {
                key: value
                for key, value in result.metrics.items()
                if "brier_score" in key
                or "expected_calibration_error" in key
                or "log_loss" in key
            },
            "epochCurves": neural.get("epoch_curves", {}),
            "shadowTestMetrics": {},
            "promotionGate": {
                "contractVersion": "unified-hard-promotion-v1",
                "passed": bool(quality_gate.get("passed", False)),
                "reasons": [
                    str(reason)[:160]
                    for reason in quality_gate_reasons[:64]
                    if isinstance(reason, str) and reason.strip()
                ],
                "requireHardPromotionEvidence": bool(
                    quality_gate.get("require_hard_promotion_evidence", False)
                ),
                "accuracyOrAucCanGrantPromotion": bool(
                    quality_gate.get("accuracy_or_auc_can_grant_promotion", False)
                ),
            },
            "status": result.status,
            "researchOnly": bool(metadata.get("research_only", False)),
            "deploymentStage": metadata.get(
                "deployment_stage",
                "quality_gated_candidate",
            ),
            "finalTradeDecision": False,
            "createdAt": finished_at,
            "updatedAt": finished_at,
        }
        self.model_versions.create_index(
            [("modelVersion", ASCENDING)], unique=True, name="modelVersion_1"
        )
        self.model_versions.update_one(
            {"modelVersion": result.model_version}, {"$set": record}, upsert=True
        )

    def save(
        self,
        request: TrainRequest,
        result: TrainResult,
        started_at: datetime,
        finished_at: datetime | None = None,
    ) -> None:
        finished_at = finished_at or datetime.now(timezone.utc)
        try:
            # The idempotency cache lives in training_runs. Register the model
            # first so a retry cannot observe a terminal run whose artifact is
            # missing from the model registry.
            self.save_model_version(request, result, finished_at)
            self.save_training_run(request, result, started_at, finished_at)
        finally:
            self.client.close()

    def load_completed_result(self, run_id: str) -> TrainResult | None:
        """Load a previously persisted terminal result for idempotent retries.

        A long neural fit can finish after the caller's socket has been
        interrupted.  Retrying the same ``run_id`` must return the original
        result instead of starting a second fit or reporting a misleading
        conflict.  Older records may not contain all response fields, so an
        incomplete record is deliberately treated as a cache miss.
        """

        try:
            record = self.training_runs.find_one(
                {"runId": run_id},
                {
                    "_id": 0,
                    "runId": 1,
                    "modelVersion": 1,
                    "status": 1,
                    "metrics": 1,
                    "artifactPath": 1,
                    "algorithm": 1,
                    "metadata": 1,
                },
            )
            if not isinstance(record, dict):
                return None
            model_version = record.get("modelVersion")
            status = record.get("status")
            metrics = record.get("metrics")
            if (
                not isinstance(model_version, str)
                or not model_version
                or status not in {"trained", "rejected"}
                or not isinstance(metrics, dict)
            ):
                return None
            metadata = record.get("metadata")
            if not isinstance(metadata, dict):
                metadata = {}
            artifact_path = record.get("artifactPath")
            algorithm = record.get("algorithm")
            return TrainResult(
                run_id=run_id,
                model_version=model_version,
                status=status,
                metrics={
                    str(key): float(value)
                    for key, value in metrics.items()
                    if isinstance(value, (int, float))
                },
                artifact_path=artifact_path if isinstance(artifact_path, str) else None,
                algorithm=algorithm if isinstance(algorithm, str) else None,
                metadata=metadata,
            )
        except Exception:
            # Idempotency lookup is best-effort.  A database outage must not
            # hide the normal training path or change its error contract.
            return None
        finally:
            self.client.close()
