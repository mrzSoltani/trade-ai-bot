from __future__ import annotations

from io import StringIO
import json
import unittest
from unittest.mock import patch

from app import cli


class SpecialistCliTests(unittest.TestCase):
    def test_serialization_failure_returns_one_valid_fail_closed_envelope(self) -> None:
        operation = "candlestick_vision_train_predict"
        original = cli.OPERATIONS[operation]

        def non_finite_result(_: dict[str, object]) -> dict[str, float]:
            return {"metric": float("-inf")}

        cli.OPERATIONS[operation] = ("candlestick_vision", non_finite_result)
        stdin = StringIO(json.dumps({"operation": operation}))
        stdout = StringIO()
        try:
            with patch.object(cli.sys, "stdin", stdin), patch.object(cli.sys, "stdout", stdout):
                code = cli.main()
        finally:
            cli.OPERATIONS[operation] = original

        self.assertEqual(code, 1)
        payload = json.loads(stdout.getvalue())
        self.assertEqual(payload["status"], "failed")
        self.assertFalse(payload["executionAllowed"])
        self.assertEqual(payload["effectiveDecisionWeight"], 0.0)
        self.assertEqual(
            payload["readiness"]["blockers"],
            ["SPECIALIST_INTERNAL_ERROR:VALUEERROR"],
        )
        self.assertRegex(
            payload["readiness"]["evidence"]["messageFingerprint"],
            r"^[a-f0-9]{16}$",
        )


if __name__ == "__main__":
    unittest.main()
