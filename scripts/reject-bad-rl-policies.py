from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Any

from pymongo import MongoClient


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "services" / "rl-lab"))

from app.config import settings  # noqa: E402
from app.quality_gate import evaluate_policy_quality  # noqa: E402


def main() -> None:
    client = MongoClient(
        settings.mongo_uri,
        serverSelectionTimeoutMS=settings.mongo_server_selection_timeout_ms,
    )
    scanned = 0
    rejected = 0
    try:
        collection = client[settings.mongo_db_name]["rlpolicies"]
        for policy in collection.find(
            {"status": {"$ne": "rejected"}},
            {"policyVersion": 1, "evaluationMetrics": 1},
        ):
            scanned += 1
            metrics: dict[str, Any] = policy.get("evaluationMetrics") or {}
            result = evaluate_policy_quality(metrics, settings)
            if result.passed:
                continue
            update = collection.update_one(
                {"_id": policy["_id"]},
                {
                    "$set": {
                        "status": "rejected",
                        "autoDeployAllowed": False,
                        "rejectionReasons": list(result.rejection_reasons),
                        "qualityGate": {
                            "passed": False,
                            "thresholds": result.thresholds,
                            "rejectionReasons": list(result.rejection_reasons),
                            "evaluatedAt": datetime.now(timezone.utc),
                        },
                        "updatedAt": datetime.now(timezone.utc),
                    }
                },
            )
            rejected += update.modified_count
        print(f"RL_POLICIES_SCANNED={scanned}")
        print(f"RL_POLICIES_REJECTED={rejected}")
    finally:
        client.close()


if __name__ == "__main__":
    main()
