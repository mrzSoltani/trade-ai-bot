import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from fastapi import HTTPException

from app.main import health, train, training_lock
from app.resource_control import HeavyTrainingLease
from app.training_schemas import RlTrainRequest


def request() -> RlTrainRequest:
    return RlTrainRequest(
        run_id="resource-lock-test",
        symbol="EURUSD",
        timeframe="M15",
        features=[[0.0] for _ in range(500)],
        prices=[1.0 for _ in range(500)],
        train_steps=1_000,
    )


class RlTrainingResourceControlTests(unittest.TestCase):
    def test_concurrent_rl_training_is_rejected_before_fit(self) -> None:
        training_lock.acquire()
        try:
            with self.assertRaises(HTTPException) as raised:
                train(request())
        finally:
            training_lock.release()

        self.assertEqual(raised.exception.status_code, 409)
        self.assertEqual(raised.exception.detail, "TRAINING_ALREADY_RUNNING")

    def test_health_reports_bounded_cpu_budget(self) -> None:
        payload = health()
        # Pydantic reads the project .env without exporting every source key.
        # The process-level thread variables below are the effective runtime
        # contract applied by app.main and therefore work for every host
        # profile (including balanced_8cpu_20gb).
        scientific = int(os.environ["OMP_NUM_THREADS"])
        torch_interop = int(os.environ["TORCH_NUM_INTEROP_THREADS"])

        self.assertEqual(payload["cpuThreadBudget"]["scientific"], scientific)
        self.assertEqual(payload["cpuThreadBudget"]["torchInterop"], torch_interop)
        self.assertEqual(os.environ["OMP_NUM_THREADS"], str(scientific))
        self.assertEqual(
            os.environ["TORCH_NUM_INTEROP_THREADS"],
            str(torch_interop),
        )
        self.assertLessEqual(scientific, os.cpu_count() or scientific)

    def test_old_legacy_plain_file_does_not_block_rl_forever(self) -> None:
        with patch.dict(os.environ, {"HEAVY_TRAINING_LOCK_PATH": ""}):
            with TemporaryDirectory() as temporary:
                lease = HeavyTrainingLease(Path(temporary), "rl-lab:upgrade")
                lease.path.parent.mkdir(parents=True)
                lease.path.write_text("", encoding="utf-8")
                old = time.time() - 120
                os.utime(lease.path, (old, old))

                lease.acquire()

                self.assertTrue(lease.acquired)
                lease.release()


if __name__ == "__main__":
    unittest.main()
