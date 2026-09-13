import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from app.resource_control import (
    HeavyTrainingBusy,
    HeavyTrainingLease,
    THREAD_ENVIRONMENT_VARIABLES,
    configure_process_threads,
    configure_torch_runtime,
)


class ScientificThreadBudgetTests(unittest.TestCase):
    def test_process_cap_overrides_oversubscribed_machine_defaults(self) -> None:
        with patch.dict(
            os.environ,
            {"OPENBLAS_NUM_THREADS": "32", "OMP_NUM_THREADS": "16"},
            clear=False,
        ):
            configure_process_threads(2, 1)

            for name in THREAD_ENVIRONMENT_VARIABLES:
                self.assertEqual(os.environ[name], "2")
            self.assertEqual(os.environ["TORCH_NUM_THREADS"], "2")
            self.assertEqual(os.environ["TORCH_NUM_INTEROP_THREADS"], "1")

    def test_loaded_torch_receives_intra_and_interop_caps(self) -> None:
        calls: list[tuple[str, int]] = []
        torch = SimpleNamespace(
            set_num_threads=lambda value: calls.append(("intra", value)),
            set_num_interop_threads=lambda value: calls.append(
                ("interop", value)
            ),
        )

        configure_torch_runtime(torch, 2, 1)

        self.assertEqual(calls, [("intra", 2), ("interop", 1)])


class HeavyTrainingLeaseTests(unittest.TestCase):
    def setUp(self) -> None:
        self._lock_environment = patch.dict(
            os.environ,
            {"HEAVY_TRAINING_LOCK_PATH": ""},
        )
        self._lock_environment.start()

    def tearDown(self) -> None:
        self._lock_environment.stop()

    def test_only_one_process_lane_can_hold_the_host_lease(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = HeavyTrainingLease(root, "model-training:test")
            second = HeavyTrainingLease(root, "rl-lab:test")
            first.acquire()
            try:
                with self.assertRaisesRegex(
                    HeavyTrainingBusy,
                    "HEAVY_TRAINING_ALREADY_RUNNING",
                ):
                    second.acquire()
            finally:
                first.release()

            second.acquire()
            self.assertTrue(second.acquired)
            second.release()
            self.assertFalse(second.path.exists())

    def test_dead_owner_is_recovered_without_recursive_deletion(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            lease = HeavyTrainingLease(root, "model-training:replacement")
            lease.path.mkdir(parents=True)
            lease.owner_file.write_text(
                json.dumps(
                    {
                        "owner": "dead-process",
                        "pid": 2_147_483_647,
                        "processCreatedAt": 0,
                        "token": "stale",
                    }
                ),
                encoding="utf-8",
            )

            lease.acquire()

            self.assertTrue(lease.acquired)
            lease.release()

    def test_old_legacy_plain_file_is_recovered_during_upgrade(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            lease = HeavyTrainingLease(root, "model-training:upgrade")
            lease.path.parent.mkdir(parents=True)
            lease.path.write_text("", encoding="utf-8")
            old = time.time() - 120
            os.utime(lease.path, (old, old))

            lease.acquire()

            self.assertTrue(lease.acquired)
            self.assertTrue(lease.owner_file.exists())
            lease.release()


if __name__ == "__main__":
    unittest.main()
