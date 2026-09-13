from __future__ import annotations

import base64
import hashlib
import hmac
import json
import math
import re
import sqlite3
import time
from uuid import uuid4
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from typing import Any, Mapping

from .schemas import OrderRequest


RISK_AUTHORIZATION_POLICY_VERSION = "pretrade-risk-v3"
_TOKEN_PART = re.compile(r"^[A-Za-z0-9_-]+$")
_HEX_64 = re.compile(r"^[a-f0-9]{64}$")
_TERMINAL_STATUSES = {"FILLED", "REJECTED"}
_ALLOWED_STATUSES = {"PENDING_SEND", "FILLED", "REJECTED", "UNCERTAIN"}


def _json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _decode_base64url(value: str) -> bytes:
    padding = "=" * (-len(value) % 4)
    return base64.urlsafe_b64decode(value + padding)


def order_request_payload(order: OrderRequest) -> dict[str, Any]:
    """Return the immutable, authorization-bound order fields.

    The signed token itself is intentionally excluded so a caller can obtain a
    fresh short-lived authorization for the *same* idempotent execution.
    """
    return {
        "executionId": order.execution_id,
        "signalId": order.signal_id,
        "symbol": order.symbol,
        "direction": order.direction,
        "lot": order.lot,
        "stopLoss": order.stop_loss,
        "takeProfit": order.take_profit,
        "confidence": order.confidence,
        "modelVersion": order.model_version,
        "modelStatus": order.model_status,
        "strategy": order.strategy,
        "trainingSymbol": order.training_symbol,
        "coordinatorBundleId": order.coordinator_bundle_id,
        "sourceModelVersions": order.source_model_versions,
        "sourceModelVersionsHash": order.source_model_versions_hash,
        "decisionKey": order.decision_key,
        "featureVectorHash": order.feature_vector_hash,
        "stateVersion": order.state_version,
        "featureCount": order.feature_count,
        "trainingScopeContract": order.training_scope_contract,
        "experienceUse": order.experience_use,
        "executionComment": order.comment,
    }


def order_request_fingerprint(order: OrderRequest) -> str:
    return _sha256(_json(order_request_payload(order)))


def _same_number(left: Any, right: float) -> bool:
    try:
        value = float(left)
    except (TypeError, ValueError):
        return False
    return math.isfinite(value) and math.isclose(
        value,
        float(right),
        rel_tol=1e-12,
        abs_tol=1e-9,
    )


def verify_risk_authorization(
    order: OrderRequest,
    secret: str,
    configured_mode: str,
    *,
    now_epoch: float | None = None,
) -> tuple[dict[str, Any] | None, list[str]]:
    """Verify signature, expiry, nonce and every execution-sensitive claim."""
    reasons: list[str] = []
    token = order.risk_authorization
    parts = token.split(".")
    if (
        len(parts) != 2
        or not all(part and _TOKEN_PART.fullmatch(part) for part in parts)
    ):
        return None, ["RISK_AUTHORIZATION_FORMAT_INVALID"]
    payload, provided_signature = parts
    expected_signature = base64.urlsafe_b64encode(
        hmac.new(
            secret.encode("utf-8"),
            payload.encode("ascii"),
            hashlib.sha256,
        ).digest()
    ).rstrip(b"=").decode("ascii")
    if not hmac.compare_digest(provided_signature, expected_signature):
        return None, ["RISK_AUTHORIZATION_SIGNATURE_INVALID"]
    try:
        claims = json.loads(_decode_base64url(payload))
    except (ValueError, UnicodeDecodeError, json.JSONDecodeError):
        return None, ["RISK_AUTHORIZATION_PAYLOAD_INVALID"]
    if not isinstance(claims, dict):
        return None, ["RISK_AUTHORIZATION_PAYLOAD_INVALID"]

    now = time.time() if now_epoch is None else float(now_epoch)
    try:
        issued_at = int(claims["issuedAt"])
        expires_at = int(claims["expiresAt"])
    except (KeyError, TypeError, ValueError):
        reasons.append("RISK_AUTHORIZATION_TIME_INVALID")
        issued_at = 0
        expires_at = 0
    if issued_at > now + 5:
        reasons.append("RISK_AUTHORIZATION_NOT_YET_VALID")
    if expires_at <= now:
        reasons.append("RISK_AUTHORIZATION_EXPIRED")
    if expires_at <= issued_at or expires_at - issued_at > 60:
        reasons.append("RISK_AUTHORIZATION_LIFETIME_INVALID")

    exact_claims: tuple[tuple[str, Any], ...] = (
        ("version", 1),
        ("policyVersion", RISK_AUTHORIZATION_POLICY_VERSION),
        ("allowed", True),
        ("nonce", order.execution_id),
        ("signalId", order.signal_id),
        ("symbol", order.symbol),
        ("direction", order.direction),
        ("modelVersion", order.model_version),
        ("modelStatus", order.model_status),
        ("strategy", order.strategy),
        ("executionComment", order.comment),
        ("accountMode", configured_mode),
        ("trainingSymbol", order.training_symbol),
        ("coordinatorBundleId", order.coordinator_bundle_id),
        ("sourceModelVersionsHash", order.source_model_versions_hash),
        ("decisionKey", order.decision_key),
        ("featureVectorHash", order.feature_vector_hash),
        ("stateVersion", order.state_version),
        ("featureCount", order.feature_count),
        ("trainingScopeContract", order.training_scope_contract),
    )
    if order.strategy == "unified_learning_canary":
        exact_claims += (("actualIsDemo", True),)
    for name, expected in exact_claims:
        if claims.get(name) != expected:
            reasons.append(f"RISK_AUTHORIZATION_{name.upper()}_MISMATCH")
    numeric_claims: tuple[tuple[str, float], ...] = (
        ("lot", order.lot),
        ("stopLoss", order.stop_loss),
        ("takeProfit", float(order.take_profit or 0.0)),
        ("confidence", order.confidence),
    )
    for name, expected in numeric_claims:
        if not _same_number(claims.get(name), expected):
            reasons.append(f"RISK_AUTHORIZATION_{name.upper()}_MISMATCH")
    try:
        authorized_entry = float(claims.get("entryPrice"))
        if not math.isfinite(authorized_entry) or authorized_entry <= 0:
            reasons.append("RISK_AUTHORIZATION_ENTRYPRICE_INVALID")
    except (TypeError, ValueError):
        reasons.append("RISK_AUTHORIZATION_ENTRYPRICE_INVALID")
    if not isinstance(claims.get("riskDecisionId"), str):
        reasons.append("RISK_AUTHORIZATION_DECISION_ID_INVALID")
    if not isinstance(claims.get("requestHash"), str) or not _HEX_64.fullmatch(
        str(claims.get("requestHash", ""))
    ):
        reasons.append("RISK_AUTHORIZATION_REQUEST_HASH_INVALID")
    try:
        snapshot_at = datetime.fromisoformat(
            str(claims["riskSnapshotTimestamp"]).replace("Z", "+00:00")
        )
        if snapshot_at.tzinfo is None:
            snapshot_at = snapshot_at.replace(tzinfo=timezone.utc)
        snapshot_epoch = snapshot_at.timestamp()
        if snapshot_epoch > issued_at + 5 or issued_at - snapshot_epoch > 60:
            reasons.append("RISK_AUTHORIZATION_SNAPSHOT_TIME_INVALID")
    except (KeyError, TypeError, ValueError, OverflowError):
        reasons.append("RISK_AUTHORIZATION_SNAPSHOT_TIME_INVALID")
    return (claims if not reasons else None), list(dict.fromkeys(reasons))


def authorization_lineage(
    claims: Mapping[str, Any],
    token: str,
) -> dict[str, Any]:
    return {
        "execution_id": claims.get("nonce"),
        "risk_decision_id": claims.get("riskDecisionId"),
        "risk_policy_version": claims.get("policyVersion"),
        "risk_request_hash": claims.get("requestHash"),
        "risk_authorization_hash": _sha256(token),
        "authorization_issued_at": claims.get("issuedAt"),
        "authorization_expires_at": claims.get("expiresAt"),
        "training_symbol": claims.get("trainingSymbol"),
        "coordinator_bundle_id": claims.get("coordinatorBundleId"),
        "source_model_versions_hash": claims.get("sourceModelVersionsHash"),
        "decision_key": claims.get("decisionKey"),
        "feature_vector_hash": claims.get("featureVectorHash"),
        "state_version": claims.get("stateVersion"),
        "feature_count": claims.get("featureCount"),
        "training_scope_contract": claims.get("trainingScopeContract"),
    }


class ExecutionLedger:
    """Durable idempotency ledger with a per-execution hash-chained audit log."""

    def __init__(self, path: str | Path) -> None:
        raw_path = str(path)
        if raw_path != ":memory:":
            Path(raw_path).expanduser().resolve().parent.mkdir(
                parents=True,
                exist_ok=True,
            )
        self._connection = sqlite3.connect(
            raw_path,
            timeout=10,
            isolation_level=None,
            check_same_thread=False,
        )
        self._connection.row_factory = sqlite3.Row
        self._lock = RLock()
        with self._lock:
            if raw_path != ":memory:":
                self._connection.execute("PRAGMA journal_mode=WAL")
                self._connection.execute("PRAGMA synchronous=FULL")
            self._connection.execute("PRAGMA foreign_keys=ON")
            self._connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS execution_intents (
                    execution_id TEXT PRIMARY KEY,
                    request_hash TEXT NOT NULL,
                    request_json TEXT NOT NULL,
                    signal_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    result_json TEXT,
                    lineage_json TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    attempts INTEGER NOT NULL DEFAULT 1
                );
                CREATE TABLE IF NOT EXISTS execution_audit_events (
                    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                    execution_id TEXT NOT NULL,
                    occurred_at_ns INTEGER NOT NULL,
                    event_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    previous_hash TEXT NOT NULL,
                    event_hash TEXT NOT NULL UNIQUE,
                    FOREIGN KEY(execution_id)
                        REFERENCES execution_intents(execution_id)
                );
                CREATE INDEX IF NOT EXISTS idx_execution_audit_id_sequence
                    ON execution_audit_events(execution_id, sequence);
                CREATE TABLE IF NOT EXISTS research_session_epochs (
                    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                    epoch_id TEXT NOT NULL UNIQUE,
                    cohort_key TEXT NOT NULL,
                    action TEXT NOT NULL,
                    started_at REAL NOT NULL,
                    baseline_equity REAL NOT NULL,
                    evidence_json TEXT NOT NULL,
                    previous_hash TEXT NOT NULL,
                    epoch_hash TEXT NOT NULL UNIQUE
                );
                CREATE INDEX IF NOT EXISTS idx_research_session_cohort_sequence
                    ON research_session_epochs(cohort_key, sequence);
                """
            )

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def start_research_session_epoch(
        self,
        cohort_key: str,
        baseline_equity: float,
        evidence: Mapping[str, Any],
        *,
        action: str,
        started_at: float | None = None,
    ) -> dict[str, Any]:
        """Append an immutable, hash-chained Demo research-session epoch.

        This deliberately lives beside, rather than inside, execution intents:
        resetting a research session must never mutate order idempotency or its
        audit chain.  Only the exact bounded action is accepted.
        """
        if action != "demo_session_reset":
            raise ValueError("RESEARCH_SESSION_ACTION_INVALID")
        normalized_cohort = str(cohort_key).strip()
        if not normalized_cohort:
            raise ValueError("RESEARCH_SESSION_COHORT_REQUIRED")
        baseline = float(baseline_equity)
        if not math.isfinite(baseline) or baseline <= 0:
            raise ValueError("RESEARCH_SESSION_BASELINE_EQUITY_INVALID")
        epoch_started_at = time.time() if started_at is None else float(started_at)
        if not math.isfinite(epoch_started_at) or epoch_started_at <= 0:
            raise ValueError("RESEARCH_SESSION_STARTED_AT_INVALID")
        epoch_id = f"demo_epoch_{uuid4().hex}"
        evidence_json = _json(dict(evidence))
        with self._lock:
            cursor = self._connection.cursor()
            cursor.execute("BEGIN IMMEDIATE")
            try:
                if not self.research_session_chain_valid(
                    normalized_cohort
                ):
                    raise RuntimeError(
                        "RESEARCH_SESSION_AUDIT_CHAIN_INVALID"
                    )
                previous = cursor.execute(
                    """
                    SELECT epoch_hash FROM research_session_epochs
                    WHERE cohort_key = ? ORDER BY sequence DESC LIMIT 1
                    """,
                    (normalized_cohort,),
                ).fetchone()
                previous_hash = (
                    str(previous["epoch_hash"])
                    if previous is not None
                    else "GENESIS"
                )
                envelope = {
                    "action": action,
                    "baselineEquity": baseline,
                    "cohortKey": normalized_cohort,
                    "epochId": epoch_id,
                    "evidence": json.loads(evidence_json),
                    "previousHash": previous_hash,
                    "startedAt": epoch_started_at,
                }
                epoch_hash = _sha256(_json(envelope))
                cursor.execute(
                    """
                    INSERT INTO research_session_epochs(
                        epoch_id, cohort_key, action, started_at,
                        baseline_equity, evidence_json, previous_hash,
                        epoch_hash
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        epoch_id,
                        normalized_cohort,
                        action,
                        epoch_started_at,
                        baseline,
                        evidence_json,
                        previous_hash,
                        epoch_hash,
                    ),
                )
                sequence = int(cursor.lastrowid)
                cursor.execute("COMMIT")
            except BaseException:
                cursor.execute("ROLLBACK")
                raise
        return {
            "sequence": sequence,
            "epochId": epoch_id,
            "cohortKey": normalized_cohort,
            "action": action,
            "startedAtEpoch": epoch_started_at,
            "startedAt": datetime.fromtimestamp(
                epoch_started_at,
                timezone.utc,
            ).isoformat(),
            "baselineEquity": baseline,
            "previousHash": previous_hash,
            "auditHead": epoch_hash,
            "chainValid": self.research_session_chain_valid(normalized_cohort),
            "persisted": True,
        }

    def latest_research_session_epoch(
        self,
        cohort_key: str,
    ) -> dict[str, Any] | None:
        normalized_cohort = str(cohort_key).strip()
        with self._lock:
            row = self._connection.execute(
                """
                SELECT * FROM research_session_epochs
                WHERE cohort_key = ? ORDER BY sequence DESC LIMIT 1
                """,
                (normalized_cohort,),
            ).fetchone()
        if row is None:
            return None
        started_at = float(row["started_at"])
        return {
            "sequence": int(row["sequence"]),
            "epochId": str(row["epoch_id"]),
            "cohortKey": str(row["cohort_key"]),
            "action": str(row["action"]),
            "startedAtEpoch": started_at,
            "startedAt": datetime.fromtimestamp(
                started_at,
                timezone.utc,
            ).isoformat(),
            "baselineEquity": float(row["baseline_equity"]),
            "evidence": json.loads(row["evidence_json"]),
            "previousHash": str(row["previous_hash"]),
            "auditHead": str(row["epoch_hash"]),
            "chainValid": self.research_session_chain_valid(
                normalized_cohort
            ),
            "persisted": True,
        }

    def research_session_chain_valid(self, cohort_key: str) -> bool:
        normalized_cohort = str(cohort_key).strip()
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT * FROM research_session_epochs
                WHERE cohort_key = ? ORDER BY sequence
                """,
                (normalized_cohort,),
            ).fetchall()
        previous_hash = "GENESIS"
        for row in rows:
            evidence = json.loads(row["evidence_json"])
            envelope = {
                "action": str(row["action"]),
                "baselineEquity": float(row["baseline_equity"]),
                "cohortKey": str(row["cohort_key"]),
                "epochId": str(row["epoch_id"]),
                "evidence": evidence,
                "previousHash": previous_hash,
                "startedAt": float(row["started_at"]),
            }
            expected = _sha256(_json(envelope))
            if (
                str(row["previous_hash"]) != previous_hash
                or str(row["epoch_hash"]) != expected
            ):
                return False
            previous_hash = str(row["epoch_hash"])
        return True

    def _append_event(
        self,
        cursor: sqlite3.Cursor,
        execution_id: str,
        event_type: str,
        payload: Mapping[str, Any],
    ) -> str:
        previous = cursor.execute(
            """
            SELECT event_hash FROM execution_audit_events
            WHERE execution_id = ? ORDER BY sequence DESC LIMIT 1
            """,
            (execution_id,),
        ).fetchone()
        previous_hash = str(previous["event_hash"]) if previous else "GENESIS"
        occurred_at_ns = time.time_ns()
        payload_json = _json(dict(payload))
        envelope = _json(
            {
                "executionId": execution_id,
                "eventType": event_type,
                "occurredAtNs": occurred_at_ns,
                "payload": json.loads(payload_json),
                "previousHash": previous_hash,
            }
        )
        event_hash = _sha256(envelope)
        cursor.execute(
            """
            INSERT INTO execution_audit_events(
                execution_id, occurred_at_ns, event_type, payload_json,
                previous_hash, event_hash
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                execution_id,
                occurred_at_ns,
                event_type,
                payload_json,
                previous_hash,
                event_hash,
            ),
        )
        return event_hash

    def reserve(
        self,
        order: OrderRequest,
        request_hash: str,
        lineage: Mapping[str, Any],
    ) -> dict[str, Any]:
        now = time.time()
        request_json = _json(order_request_payload(order))
        lineage_json = _json(dict(lineage))
        with self._lock:
            cursor = self._connection.cursor()
            cursor.execute("BEGIN IMMEDIATE")
            try:
                row = cursor.execute(
                    "SELECT * FROM execution_intents WHERE execution_id = ?",
                    (order.execution_id,),
                ).fetchone()
                if row is None:
                    cursor.execute(
                        """
                        INSERT INTO execution_intents(
                            execution_id, request_hash, request_json, signal_id,
                            status, lineage_json, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, 'PENDING_SEND', ?, ?, ?)
                        """,
                        (
                            order.execution_id,
                            request_hash,
                            request_json,
                            order.signal_id,
                            lineage_json,
                            now,
                            now,
                        ),
                    )
                    self._append_event(
                        cursor,
                        order.execution_id,
                        "EXECUTION_RESERVED",
                        {
                            "requestHash": request_hash,
                            "signalId": order.signal_id,
                            "riskDecisionId": lineage.get("risk_decision_id"),
                        },
                    )
                    cursor.execute("COMMIT")
                    return {"state": "new", "status": "PENDING_SEND"}
                cursor.execute(
                    """
                    UPDATE execution_intents
                    SET attempts = attempts + 1, updated_at = ?
                    WHERE execution_id = ?
                    """,
                    (now, order.execution_id),
                )
                if str(row["request_hash"]) != request_hash:
                    self._append_event(
                        cursor,
                        order.execution_id,
                        "IDEMPOTENCY_CONFLICT_BLOCKED",
                        {
                            "originalRequestHash": row["request_hash"],
                            "replayedRequestHash": request_hash,
                        },
                    )
                    cursor.execute("COMMIT")
                    return {"state": "conflict", "status": row["status"]}
                self._append_event(
                    cursor,
                    order.execution_id,
                    "IDEMPOTENT_REPLAY_OBSERVED",
                    {"status": row["status"]},
                )
                cursor.execute("COMMIT")
                return {
                    "state": (
                        "terminal"
                        if str(row["status"]) in _TERMINAL_STATUSES
                        else "reconcile"
                    ),
                    "status": row["status"],
                    "result": (
                        json.loads(row["result_json"])
                        if row["result_json"]
                        else None
                    ),
                }
            except BaseException:
                cursor.execute("ROLLBACK")
                raise

    def finalize(
        self,
        execution_id: str,
        status: str,
        result: Mapping[str, Any],
        *,
        event_type: str,
    ) -> None:
        if status not in _ALLOWED_STATUSES:
            raise ValueError("EXECUTION_LEDGER_STATUS_INVALID")
        result_json = _json(dict(result))
        with self._lock:
            cursor = self._connection.cursor()
            cursor.execute("BEGIN IMMEDIATE")
            try:
                row = cursor.execute(
                    "SELECT status FROM execution_intents WHERE execution_id = ?",
                    (execution_id,),
                ).fetchone()
                if row is None:
                    raise KeyError("EXECUTION_LEDGER_RECORD_NOT_FOUND")
                existing_status = str(row["status"])
                if (
                    existing_status in _TERMINAL_STATUSES
                    and existing_status != status
                ):
                    raise ValueError("EXECUTION_LEDGER_TERMINAL_STATE_CONFLICT")
                cursor.execute(
                    """
                    UPDATE execution_intents
                    SET status = ?, result_json = ?, updated_at = ?
                    WHERE execution_id = ?
                    """,
                    (status, result_json, time.time(), execution_id),
                )
                self._append_event(
                    cursor,
                    execution_id,
                    event_type,
                    {
                        "status": status,
                        "resultHash": _sha256(result_json),
                    },
                )
                cursor.execute("COMMIT")
            except BaseException:
                cursor.execute("ROLLBACK")
                raise

    def get(self, execution_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM execution_intents WHERE execution_id = ?",
                (execution_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "execution_id": row["execution_id"],
            "request_hash": row["request_hash"],
            "request": json.loads(row["request_json"]),
            "signal_id": row["signal_id"],
            "status": row["status"],
            "result": json.loads(row["result_json"]) if row["result_json"] else None,
            "lineage": json.loads(row["lineage_json"]),
            "created_at": float(row["created_at"]),
            "updated_at": float(row["updated_at"]),
            "attempts": int(row["attempts"]),
        }

    def audit_lineage(self, execution_id: str) -> dict[str, Any]:
        with self._lock:
            events = self._connection.execute(
                """
                SELECT * FROM execution_audit_events
                WHERE execution_id = ? ORDER BY sequence
                """,
                (execution_id,),
            ).fetchall()
        previous_hash = "GENESIS"
        valid = True
        for event in events:
            payload = json.loads(event["payload_json"])
            envelope = _json(
                {
                    "executionId": execution_id,
                    "eventType": event["event_type"],
                    "occurredAtNs": int(event["occurred_at_ns"]),
                    "payload": payload,
                    "previousHash": previous_hash,
                }
            )
            expected = _sha256(envelope)
            if (
                event["previous_hash"] != previous_hash
                or event["event_hash"] != expected
            ):
                valid = False
                break
            previous_hash = str(event["event_hash"])
        return {
            "event_count": len(events),
            "audit_head": previous_hash,
            "chain_valid": valid,
        }
