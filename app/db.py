from __future__ import annotations

import hashlib
import os
import secrets
import sqlite3
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterator

from app.pricing import inr_to_micro_inr, micro_inr_to_inr


class BudgetExceededError(Exception):
    def __init__(self, key_record: "VirtualKeyRecord", reservation_micro_inr: int) -> None:
        self.key_record = key_record
        self.reservation_micro_inr = reservation_micro_inr
        super().__init__("Virtual key budget exceeded")


class InvalidKeyError(Exception):
    pass


class KeyDisabledError(Exception):
    pass


@dataclass(frozen=True)
class VirtualKeyRecord:
    id: str
    name: str
    key_prefix: str
    budget_micro_inr: int
    spent_micro_inr: int
    reserved_micro_inr: int
    is_active: bool
    created_at: str

    @property
    def remaining_micro_inr(self) -> int:
        return max(0, self.budget_micro_inr - self.spent_micro_inr - self.reserved_micro_inr)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "key_prefix": self.key_prefix,
            "budget_inr": micro_inr_to_inr(self.budget_micro_inr),
            "spent_inr": micro_inr_to_inr(self.spent_micro_inr),
            "reserved_inr": micro_inr_to_inr(self.reserved_micro_inr),
            "remaining_inr": micro_inr_to_inr(self.remaining_micro_inr),
            "is_active": self.is_active,
            "created_at": self.created_at,
        }


def hash_virtual_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def generate_virtual_key() -> tuple[str, str, str]:
    raw_key = f"lgw_{secrets.token_hex(16)}"
    return raw_key, hash_virtual_key(raw_key), raw_key[:12]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class GatewayDB:
    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        parent = os.path.dirname(os.path.abspath(db_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=5.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    @contextmanager
    def _immediate_tx(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.execute("COMMIT")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        conn = self._connect()
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS virtual_keys (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    key_hash TEXT NOT NULL UNIQUE,
                    key_prefix TEXT NOT NULL,
                    budget_micro_inr INTEGER NOT NULL CHECK (budget_micro_inr >= 0),
                    spent_micro_inr INTEGER NOT NULL DEFAULT 0 CHECK (spent_micro_inr >= 0),
                    reserved_micro_inr INTEGER NOT NULL DEFAULT 0 CHECK (reserved_micro_inr >= 0),
                    is_active INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS usage_logs (
                    id TEXT PRIMARY KEY,
                    key_id TEXT NOT NULL REFERENCES virtual_keys(id),
                    key_prefix TEXT NOT NULL,
                    requested_model TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    resolved_model TEXT NOT NULL,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    total_tokens INTEGER NOT NULL DEFAULT 0,
                    cost_micro_inr INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL,
                    http_status INTEGER NOT NULL,
                    latency_ms INTEGER NOT NULL DEFAULT 0,
                    fallback_used INTEGER NOT NULL DEFAULT 0,
                    error_message TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_usage_logs_key_created
                    ON usage_logs(key_id, created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_virtual_keys_prefix
                    ON virtual_keys(key_prefix);
                """
            )
        finally:
            conn.close()

    @staticmethod
    def _row_to_key(row: sqlite3.Row) -> VirtualKeyRecord:
        return VirtualKeyRecord(
            id=row["id"],
            name=row["name"],
            key_prefix=row["key_prefix"],
            budget_micro_inr=row["budget_micro_inr"],
            spent_micro_inr=row["spent_micro_inr"],
            reserved_micro_inr=row["reserved_micro_inr"],
            is_active=bool(row["is_active"]),
            created_at=row["created_at"],
        )

    def ping(self) -> bool:
        conn = self._connect()
        try:
            conn.execute("SELECT 1").fetchone()
            return True
        finally:
            conn.close()

    def create_key(self, name: str, budget_inr: float) -> tuple[VirtualKeyRecord, str]:
        raw_key, key_hash, key_prefix = generate_virtual_key()
        key_id = str(uuid.uuid4())
        budget_micro = inr_to_micro_inr(budget_inr)
        created_at = _utc_now_iso()
        with self._immediate_tx() as conn:
            conn.execute(
                """
                INSERT INTO virtual_keys (
                    id, name, key_hash, key_prefix, budget_micro_inr,
                    spent_micro_inr, reserved_micro_inr, is_active, created_at
                ) VALUES (?, ?, ?, ?, ?, 0, 0, 1, ?)
                """,
                (key_id, name, key_hash, key_prefix, budget_micro, created_at),
            )
            row = conn.execute("SELECT * FROM virtual_keys WHERE id = ?", (key_id,)).fetchone()
        return self._row_to_key(row), raw_key

    def authenticate_key(self, raw_key: str) -> VirtualKeyRecord:
        key_hash = hash_virtual_key(raw_key)
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT * FROM virtual_keys WHERE key_hash = ?",
                (key_hash,),
            ).fetchone()
        finally:
            conn.close()
        if row is None:
            raise InvalidKeyError("Invalid virtual API key")
        record = self._row_to_key(row)
        if not record.is_active:
            raise KeyDisabledError("Virtual API key is revoked/disabled")
        return record

    def list_keys(self) -> list[VirtualKeyRecord]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM virtual_keys ORDER BY created_at DESC"
            ).fetchall()
        finally:
            conn.close()
        return [self._row_to_key(r) for r in rows]

    def get_key_by_id(self, key_id: str) -> VirtualKeyRecord | None:
        conn = self._connect()
        try:
            row = conn.execute("SELECT * FROM virtual_keys WHERE id = ?", (key_id,)).fetchone()
        finally:
            conn.close()
        return self._row_to_key(row) if row else None

    def get_key_by_prefix(self, key_prefix: str) -> VirtualKeyRecord | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT * FROM virtual_keys WHERE key_prefix = ?",
                (key_prefix,),
            ).fetchone()
        finally:
            conn.close()
        return self._row_to_key(row) if row else None

    def update_key(
        self,
        key_id: str,
        *,
        budget_inr: float | None = None,
        is_active: bool | None = None,
    ) -> VirtualKeyRecord | None:
        with self._immediate_tx() as conn:
            row = conn.execute("SELECT * FROM virtual_keys WHERE id = ?", (key_id,)).fetchone()
            if row is None:
                return None
            new_budget = (
                inr_to_micro_inr(budget_inr)
                if budget_inr is not None
                else row["budget_micro_inr"]
            )
            new_active = int(is_active) if is_active is not None else row["is_active"]
            conn.execute(
                "UPDATE virtual_keys SET budget_micro_inr = ?, is_active = ? WHERE id = ?",
                (new_budget, new_active, key_id),
            )
            updated = conn.execute("SELECT * FROM virtual_keys WHERE id = ?", (key_id,)).fetchone()
        return self._row_to_key(updated)

    def reserve_budget(self, key_id: str, reservation_micro_inr: int) -> VirtualKeyRecord:
        """Atomically verify remaining budget and reserve estimated cost.

        Uses BEGIN IMMEDIATE so concurrent requests on the same key serialize
        their check-and-reserve step and cannot race past the budget cap.
        """
        with self._immediate_tx() as conn:
            row = conn.execute("SELECT * FROM virtual_keys WHERE id = ?", (key_id,)).fetchone()
            if row is None:
                raise InvalidKeyError("Virtual API key not found")
            record = self._row_to_key(row)
            if not record.is_active:
                raise KeyDisabledError("Virtual API key is revoked/disabled")

            projected = record.spent_micro_inr + record.reserved_micro_inr + reservation_micro_inr
            if record.spent_micro_inr >= record.budget_micro_inr or projected > record.budget_micro_inr:
                raise BudgetExceededError(record, reservation_micro_inr)

            conn.execute(
                "UPDATE virtual_keys SET reserved_micro_inr = reserved_micro_inr + ? WHERE id = ?",
                (reservation_micro_inr, key_id),
            )
            updated = conn.execute("SELECT * FROM virtual_keys WHERE id = ?", (key_id,)).fetchone()
        return self._row_to_key(updated)

    def settle_and_log(
        self,
        *,
        key_id: str,
        key_prefix: str,
        reservation_micro_inr: int,
        actual_cost_micro_inr: int,
        requested_model: str,
        provider: str,
        resolved_model: str,
        prompt_tokens: int,
        completion_tokens: int,
        status: str,
        http_status: int,
        latency_ms: int,
        fallback_used: bool,
        error_message: str | None = None,
    ) -> str:
        """Atomically release reservation, add actual spend, and write usage_logs."""
        log_id = str(uuid.uuid4())
        total_tokens = prompt_tokens + completion_tokens
        created_at = _utc_now_iso()
        with self._immediate_tx() as conn:
            if reservation_micro_inr > 0 or actual_cost_micro_inr > 0:
                conn.execute(
                    """
                    UPDATE virtual_keys
                    SET reserved_micro_inr = MAX(0, reserved_micro_inr - ?),
                        spent_micro_inr = spent_micro_inr + ?
                    WHERE id = ?
                    """,
                    (reservation_micro_inr, actual_cost_micro_inr, key_id),
                )
            conn.execute(
                """
                INSERT INTO usage_logs (
                    id, key_id, key_prefix, requested_model, provider, resolved_model,
                    prompt_tokens, completion_tokens, total_tokens, cost_micro_inr,
                    status, http_status, latency_ms, fallback_used, error_message, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    log_id,
                    key_id,
                    key_prefix,
                    requested_model,
                    provider,
                    resolved_model,
                    prompt_tokens,
                    completion_tokens,
                    total_tokens,
                    actual_cost_micro_inr,
                    status,
                    http_status,
                    latency_ms,
                    int(fallback_used),
                    error_message,
                    created_at,
                ),
            )
        return log_id

    def get_usage_summary(
        self,
        *,
        key_id: str | None = None,
        limit: int = 50,
    ) -> dict:
        conn = self._connect()
        try:
            where = "WHERE key_id = ?" if key_id else ""
            params: tuple = (key_id,) if key_id else ()

            agg = conn.execute(
                f"""
                SELECT
                    COUNT(*) AS total_requests,
                    COALESCE(SUM(CASE WHEN status IN ('success', 'fallback_success') THEN 1 ELSE 0 END), 0) AS successful_requests,
                    COALESCE(SUM(CASE WHEN fallback_used = 1 THEN 1 ELSE 0 END), 0) AS fallback_requests,
                    COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                    COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                    COALESCE(SUM(total_tokens), 0) AS total_tokens,
                    COALESCE(SUM(cost_micro_inr), 0) AS total_cost_micro_inr
                FROM usage_logs
                {where}
                """,
                params,
            ).fetchone()

            by_model_rows = conn.execute(
                f"""
                SELECT
                    provider,
                    resolved_model,
                    COUNT(*) AS requests,
                    COALESCE(SUM(total_tokens), 0) AS total_tokens,
                    COALESCE(SUM(cost_micro_inr), 0) AS cost_micro_inr
                FROM usage_logs
                {where}
                GROUP BY provider, resolved_model
                ORDER BY cost_micro_inr DESC
                """,
                params,
            ).fetchall()

            recent_rows = conn.execute(
                f"""
                SELECT * FROM usage_logs
                {where}
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (*params, limit),
            ).fetchall()

            key_info = None
            if key_id:
                krow = conn.execute(
                    "SELECT * FROM virtual_keys WHERE id = ?", (key_id,)
                ).fetchone()
                if krow:
                    key_info = self._row_to_key(krow).to_dict()
        finally:
            conn.close()

        return {
            "key": key_info,
            "summary": {
                "total_requests": agg["total_requests"],
                "successful_requests": agg["successful_requests"],
                "fallback_requests": agg["fallback_requests"],
                "prompt_tokens": agg["prompt_tokens"],
                "completion_tokens": agg["completion_tokens"],
                "total_tokens": agg["total_tokens"],
                "total_cost_inr": micro_inr_to_inr(agg["total_cost_micro_inr"]),
            },
            "by_model": [
                {
                    "provider": r["provider"],
                    "model": r["resolved_model"],
                    "requests": r["requests"],
                    "total_tokens": r["total_tokens"],
                    "cost_inr": micro_inr_to_inr(r["cost_micro_inr"]),
                }
                for r in by_model_rows
            ],
            "recent_requests": [
                {
                    "id": r["id"],
                    "key_id": r["key_id"],
                    "key_prefix": r["key_prefix"],
                    "requested_model": r["requested_model"],
                    "provider": r["provider"],
                    "resolved_model": r["resolved_model"],
                    "prompt_tokens": r["prompt_tokens"],
                    "completion_tokens": r["completion_tokens"],
                    "total_tokens": r["total_tokens"],
                    "cost_inr": micro_inr_to_inr(r["cost_micro_inr"]),
                    "status": r["status"],
                    "http_status": r["http_status"],
                    "latency_ms": r["latency_ms"],
                    "fallback_used": bool(r["fallback_used"]),
                    "error_message": r["error_message"],
                    "created_at": r["created_at"],
                }
                for r in recent_rows
            ],
        }
