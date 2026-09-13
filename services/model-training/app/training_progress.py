from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from threading import RLock
from time import monotonic
from typing import Any


_lock = RLock()
_active: dict[str, Any] | None = None
_started_monotonic: float | None = None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def begin_training_progress(*, run_id: str, algorithm: str, model_type: str,
                            training_symbol: str | None) -> None:
    global _active, _started_monotonic
    with _lock:
        _started_monotonic = monotonic()
        _active = {
            "contractVersion": "model-training-live-progress-v1",
            "runId": run_id,
            "algorithm": algorithm,
            "modelType": model_type,
            "trainingSymbol": training_symbol,
            "stage": "validating_dataset",
            "percent": 0.0,
            "startedAt": _now(),
            "updatedAt": _now(),
            "completedEvaluations": 0,
            "totalEvaluations": None,
            "fold": None,
            "totalFolds": None,
            "seedIndex": None,
            "totalSeeds": None,
            "epoch": None,
            "totalEpochs": None,
            "etaSeconds": None,
        }


def update_training_progress(**values: Any) -> None:
    global _active
    with _lock:
        if _active is None:
            return
        _active.update(values)
        _active["updatedAt"] = _now()
        percent = _active.get("percent")
        if isinstance(percent, (int, float)):
            bounded = max(0.0, min(100.0, float(percent)))
            _active["percent"] = bounded
            elapsed = monotonic() - (_started_monotonic or monotonic())
            _active["elapsedSeconds"] = round(elapsed, 1)
            if bounded > 0.0 and bounded < 100.0:
                _active["etaSeconds"] = round(elapsed * (100.0 - bounded) / bounded)


def finish_training_progress(stage: str) -> None:
    update_training_progress(stage=stage, percent=100.0, etaSeconds=0)


def checkpoint_training_progress(stage: str = "chunk_checkpointed") -> None:
    """Mark a durable pause without pretending the full run is complete."""

    global _active
    with _lock:
        if _active is None:
            return
        _active["stage"] = stage
        _active["updatedAt"] = _now()
        _active["etaSeconds"] = None


def current_training_progress() -> dict[str, Any] | None:
    with _lock:
        return deepcopy(_active)
