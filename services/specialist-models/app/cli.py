"""JSON stdin/stdout entrypoint for bounded specialist research jobs."""

from __future__ import annotations

import json
from hashlib import sha256
import re
import sys

from .causal_specialists import run_candlestick_vision, run_cross_asset_gnn
from .diffusion_scenario import run_diffusion_baseline
from .stable_inference import run_stable_specialist_inference


OPERATIONS = {
    "diffusion_train_predict": ("diffusion_scenarios", run_diffusion_baseline),
    "cross_asset_gnn_train_predict": ("cross_asset_gnn", run_cross_asset_gnn),
    "candlestick_vision_train_predict": (
        "candlestick_vision",
        run_candlestick_vision,
    ),
    "specialist_stable_inference_bundle": (
        "specialist_stable_inference_bundle",
        run_stable_specialist_inference,
    ),
}


def _encoded(value: object) -> str:
    """Serialize fully before touching stdout so a failure cannot corrupt it."""
    return json.dumps(value, separators=(",", ":"), allow_nan=False)


def _public_error_blocker(error: Exception) -> tuple[str, str]:
    error_type = type(error).__name__.upper()
    message = str(error).strip()
    public_code = message.upper() if re.fullmatch(r"[A-Z][A-Z0-9_:-]{0,159}", message) else error_type
    fingerprint = sha256(f"{error_type}:{message}".encode("utf-8", errors="replace")).hexdigest()[:16]
    return f"SPECIALIST_INTERNAL_ERROR:{public_code}", fingerprint


def main() -> int:
    payload: dict[str, object] = {}
    try:
        payload = json.load(sys.stdin)
        operation = payload.get("operation")
        selected = OPERATIONS.get(operation)
        if selected is None:
            raise ValueError("SPECIALIST_OPERATION_UNSUPPORTED")
        _, runner = selected
        result = runner(payload)
        sys.stdout.write(_encoded(result))
        return 0
    except Exception as error:  # fail closed at the process boundary
        operation = payload.get("operation") if isinstance(payload, dict) else None
        algorithm = OPERATIONS.get(operation, ("unknown_specialist", None))[0]
        blocker, fingerprint = _public_error_blocker(error)
        sys.stdout.write(
            _encoded({
                "contractVersion": "specialist-shadow-v1",
                "algorithm": algorithm,
                "status": "failed",
                "stage": "research_shadow",
                "researchOnly": True,
                "shadowOnly": True,
                "executionAllowed": False,
                "effectiveDecisionWeight": 0.0,
                "readiness": {
                    "ready": False,
                    "blockers": [blocker],
                    "evidence": {
                        "exceptionType": type(error).__name__,
                        "messageFingerprint": fingerprint,
                    },
                },
            })
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
