from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import sys

from pymongo import MongoClient


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "services" / "model-training"))

from app.config import settings  # noqa: E402


def main() -> None:
    client = MongoClient(
        settings.mongo_uri,
        serverSelectionTimeoutMS=2_000,
    )
    try:
        result = client[settings.mongo_db_name]["modelversions"].update_many(
            {
                "status": "trained",
                "validationMetrics.test_net_return_proxy": {"$lte": 0},
            },
            {
                "$set": {
                    "status": "rejected",
                    "rejectionReason": "NEGATIVE_OUT_OF_SAMPLE_RETURN",
                    "updatedAt": datetime.now(timezone.utc),
                }
            },
        )
        print(f"REJECTED_MODELS_UPDATED={result.modified_count}")
    finally:
        client.close()


if __name__ == "__main__":
    main()
