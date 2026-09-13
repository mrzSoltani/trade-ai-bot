from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
from typing import Any, Iterator
from uuid import uuid4


THREAD_ENVIRONMENT_VARIABLES = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
)


def configure_process_threads(cpu_threads: int, interop_threads: int) -> None:
    bounded_cpu = max(1, int(cpu_threads))
    bounded_interop = max(1, int(interop_threads))
    for name in THREAD_ENVIRONMENT_VARIABLES:
        os.environ[name] = str(bounded_cpu)
    os.environ["TORCH_NUM_THREADS"] = str(bounded_cpu)
    os.environ["TORCH_NUM_INTEROP_THREADS"] = str(bounded_interop)


def configure_torch_runtime(
    torch_module: Any,
    cpu_threads: int | None = None,
    interop_threads: int | None = None,
) -> None:
    intra = max(
        1,
        int(cpu_threads or os.environ.get("TORCH_NUM_THREADS", "2")),
    )
    interop = max(
        1,
        int(
            interop_threads
            or os.environ.get("TORCH_NUM_INTEROP_THREADS", "1")
        ),
    )
    torch_module.set_num_threads(intra)
    set_interop = getattr(torch_module, "set_num_interop_threads", None)
    if callable(set_interop):
        try:
            set_interop(interop)
        except RuntimeError:
            pass


class HeavyTrainingBusy(RuntimeError):
    pass


class HeavyTrainingLease:
    """Atomic host-wide lease shared with the model-training service."""

    def __init__(self, project_root: Path, owner: str) -> None:
        configured = os.environ.get("HEAVY_TRAINING_LOCK_PATH", "").strip()
        path = Path(configured) if configured else (
            project_root / "storage" / "runtime" / "heavy-training.lock"
        )
        if not path.is_absolute():
            path = project_root / path
        self.path = path.resolve()
        self.owner_file = self.path / "owner.json"
        self.owner = owner[:160]
        self.token = uuid4().hex
        self.acquired = False

    @staticmethod
    def _process_creation_time() -> float | None:
        try:
            import psutil

            return float(psutil.Process(os.getpid()).create_time())
        except Exception:
            return None

    @staticmethod
    def _owner_is_alive(owner: dict[str, object]) -> bool:
        try:
            pid = int(owner.get("pid", 0))
        except (TypeError, ValueError):
            return False
        if pid <= 0:
            return False
        expected_created = owner.get("processCreatedAt")
        try:
            import psutil

            process = psutil.Process(pid)
            if expected_created is not None:
                return abs(
                    process.create_time() - float(expected_created)
                ) < 1.0
            return process.is_running()
        except ImportError:
            try:
                os.kill(pid, 0)
                return True
            except OSError:
                return False
        except Exception:
            return False

    def _read_owner(self) -> dict[str, object] | None:
        try:
            value = json.loads(self.owner_file.read_text(encoding="utf-8"))
            return value if isinstance(value, dict) else None
        except (OSError, ValueError, TypeError):
            return None

    def _recover_stale_lease(self) -> bool:
        # Backward-compatible recovery for the legacy plain-file lease.  Only
        # old files with no live owner are removed; a fresh or exclusively
        # held file remains fail-closed.
        try:
            if self.path.is_file():
                if time.time() - self.path.stat().st_mtime < 30:
                    return False
                legacy_owner: dict[str, object] | None = None
                try:
                    parsed = json.loads(self.path.read_text(encoding="utf-8"))
                    legacy_owner = parsed if isinstance(parsed, dict) else None
                except (OSError, ValueError, TypeError):
                    legacy_owner = None
                if legacy_owner is not None and self._owner_is_alive(legacy_owner):
                    return False
                self.path.unlink()
                return True
        except OSError:
            return False
        owner = self._read_owner()
        if owner is not None and self._owner_is_alive(owner):
            return False
        if owner is None:
            try:
                if time.time() - self.path.stat().st_mtime < 5:
                    return False
            except OSError:
                return True
        try:
            self.owner_file.unlink(missing_ok=True)
            self.path.rmdir()
            return True
        except OSError:
            return False

    def acquire(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(2):
            try:
                self.path.mkdir()
            except FileExistsError:
                if self._recover_stale_lease():
                    continue
                raise HeavyTrainingBusy("HEAVY_TRAINING_ALREADY_RUNNING")
            payload = {
                "owner": self.owner,
                "pid": os.getpid(),
                "processCreatedAt": self._process_creation_time(),
                "acquiredAt": datetime.now(timezone.utc).isoformat(),
                "token": self.token,
            }
            try:
                self.owner_file.write_text(
                    json.dumps(payload, sort_keys=True),
                    encoding="utf-8",
                )
            except Exception:
                try:
                    self.path.rmdir()
                except OSError:
                    pass
                raise
            self.acquired = True
            return
        raise HeavyTrainingBusy("HEAVY_TRAINING_ALREADY_RUNNING")

    def release(self) -> None:
        if not self.acquired:
            return
        owner = self._read_owner()
        if owner is not None and owner.get("token") != self.token:
            self.acquired = False
            return
        try:
            self.owner_file.unlink(missing_ok=True)
            self.path.rmdir()
        finally:
            self.acquired = False


@contextmanager
def heavy_training_lease(
    project_root: Path,
    owner: str,
) -> Iterator[None]:
    lease = HeavyTrainingLease(project_root, owner)
    lease.acquire()
    try:
        yield
    finally:
        lease.release()
