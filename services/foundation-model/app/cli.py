from __future__ import annotations

import json
import sys

from .forecast import forecast_batch


def main() -> int:
    try:
        payload = json.load(sys.stdin)
        print(json.dumps(forecast_batch(payload), separators=(",", ":")))
        return 0
    except Exception as error:
        print(
            json.dumps(
                {
                    "error": error.__class__.__name__,
                    "detail": str(error),
                    "researchOnly": True,
                    "executionAllowed": False,
                },
                separators=(",", ":"),
            ),
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
