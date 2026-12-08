"""Quota manager for LLM Gateway budget and spend enforcement.

Enforces monthly, per-request, and per-analysis spending limits alongside
daily request/token budgets, per-minute rate limiting, and maximum concurrent
inference requests using durable SQLite records. All accounting is UTC-based.

Key guarantees:
  - Concurrency-safe admission via threading lock + SQLite BEGIN IMMEDIATE.
  - Authoritative separation of confirmed provider costs vs. reserved holds.
  - Fail-closed admission: if spending cannot be verified, new LLM calls are denied.
  - Stale reservations from crashed or cancelled requests are reclaimed on a TTL.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, Optional

logger = logging.getLogger(__name__)


@dataclass
class QuotaDecision:
    """Outcome of a quota admission check."""

    allowed: bool
    reason: Optional[str] = None
    remaining_requests: Optional[int] = None
    remaining_tokens: Optional[int] = None
    remaining_monthly_spend_usd: Optional[float] = None
    reservation_id: Optional[str] = None
    retry_after_seconds: Optional[float] = None


@dataclass
class UsageRecord:
    """A single recorded inference usage event."""

    timestamp_utc: str
    request_id: str
    provider: str
    model: str
    operation: str
    repo_id: Optional[str]
    input_tokens: int
    output_tokens: int
    total_tokens: int
    ttft_ms: Optional[float]
    total_latency_ms: Optional[float]
    success: bool
    error_category: Optional[str] = None
    analysis_id: Optional[str] = None
    confirmed_cost_usd: Optional[float] = None
    cost_status: str = "unknown"  # "confirmed", "estimated", or "unknown"
    retries: int = 0


class QuotaManager:
    """Thread-safe, fail-closed quota and spend enforcement backed by SQLite."""

    def __init__(
        self,
        db_path: Path,
        daily_request_budget: int = 100,
        daily_token_budget: int = 50_000,
        per_minute_request_limit: int = 20,
        per_minute_token_limit: int = 10_000,
        max_concurrent_requests: int = 2,
        reservation_ttl_seconds: int = 300,
        monthly_spend_limit_usd: Optional[float] = None,
        per_request_spend_limit_usd: Optional[float] = None,
        per_analysis_spend_limit_usd: Optional[float] = None,
    ):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.daily_request_budget = daily_request_budget
        self.daily_token_budget = daily_token_budget
        self.per_minute_request_limit = per_minute_request_limit
        self.per_minute_token_limit = per_minute_token_limit
        self.max_concurrent_requests = max_concurrent_requests
        self.reservation_ttl_seconds = reservation_ttl_seconds
        self.monthly_spend_limit_usd = monthly_spend_limit_usd
        self.per_request_spend_limit_usd = per_request_spend_limit_usd
        self.per_analysis_spend_limit_usd = per_analysis_spend_limit_usd
        self._lock = threading.Lock()
        self._conn: Optional[sqlite3.Connection] = None
        self._init_schema()

    # ------------------------------------------------------------------ #
    # Connection & schema
    # ------------------------------------------------------------------ #
    def _connect(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(
                str(self.db_path),
                check_same_thread=False,
                isolation_level=None,
                timeout=10.0,
            )
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
        return self._conn

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def _init_schema(self) -> None:
        with self._lock:
            conn = self._connect()
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS quota_state (
                    utc_date TEXT PRIMARY KEY,
                    requests INTEGER NOT NULL DEFAULT 0,
                    tokens INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS reservations (
                    reservation_id TEXT PRIMARY KEY,
                    request_id TEXT NOT NULL,
                    estimated_tokens INTEGER NOT NULL,
                    reserved_cost_usd REAL NOT NULL DEFAULT 0.0,
                    analysis_id TEXT,
                    utc_month TEXT,
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS rate_limits (
                    minute_bucket TEXT PRIMARY KEY,
                    requests INTEGER NOT NULL DEFAULT 0,
                    tokens INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS monthly_spend (
                    utc_month TEXT PRIMARY KEY,
                    confirmed_cost_usd REAL NOT NULL DEFAULT 0.0,
                    reserved_cost_usd REAL NOT NULL DEFAULT 0.0,
                    requests INTEGER NOT NULL DEFAULT 0,
                    tokens INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS analysis_spend (
                    analysis_id TEXT PRIMARY KEY,
                    confirmed_cost_usd REAL NOT NULL DEFAULT 0.0,
                    reserved_cost_usd REAL NOT NULL DEFAULT 0.0,
                    llm_calls INTEGER NOT NULL DEFAULT 0,
                    tokens INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS usage_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_utc TEXT NOT NULL,
                    request_id TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    operation TEXT NOT NULL,
                    repo_id TEXT,
                    analysis_id TEXT,
                    input_tokens INTEGER NOT NULL DEFAULT 0,
                    output_tokens INTEGER NOT NULL DEFAULT 0,
                    total_tokens INTEGER NOT NULL DEFAULT 0,
                    confirmed_cost_usd REAL,
                    cost_status TEXT NOT NULL DEFAULT 'unknown',
                    retries INTEGER NOT NULL DEFAULT 0,
                    ttft_ms REAL,
                    total_latency_ms REAL,
                    success INTEGER NOT NULL DEFAULT 1,
                    error_category TEXT
                );
                """
            )
            self._ensure_column(conn, "reservations", "reserved_cost_usd", "REAL NOT NULL DEFAULT 0.0")
            self._ensure_column(conn, "reservations", "analysis_id", "TEXT")
            self._ensure_column(conn, "reservations", "utc_month", "TEXT")
            self._ensure_column(conn, "usage_events", "analysis_id", "TEXT")
            self._ensure_column(conn, "usage_events", "confirmed_cost_usd", "REAL")
            self._ensure_column(conn, "usage_events", "cost_status", "TEXT NOT NULL DEFAULT 'unknown'")
            self._ensure_column(conn, "usage_events", "retries", "INTEGER NOT NULL DEFAULT 0")

    @staticmethod
    def _ensure_column(conn: sqlite3.Connection, table: str, column: str, col_type: str) -> None:
        cols = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
        if column not in cols:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {col_type}")

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _utc_date() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    @staticmethod
    def _utc_month() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m")

    @staticmethod
    def _utc_minute() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M")

    @staticmethod
    def _utc_now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()

    def _reclaim_stale_reservations(self, conn: sqlite3.Connection) -> None:
        """Delete reservations past their TTL and release their token/spend holds."""
        now = self._utc_now_iso()
        stale = conn.execute(
            "SELECT reservation_id, estimated_tokens, reserved_cost_usd, analysis_id, utc_month "
            "FROM reservations WHERE expires_at < ?",
            (now,),
        ).fetchall()
        for row in stale:
            res_id = row["reservation_id"]
            est_tokens = row["estimated_tokens"]
            res_cost = float(row["reserved_cost_usd"] or 0.0)
            analysis_id = row["analysis_id"]
            utc_month = row["utc_month"] or self._utc_month()

            conn.execute(
                "UPDATE quota_state SET tokens = MAX(0, tokens - ?) WHERE utc_date = ?",
                (est_tokens, self._utc_date()),
            )
            if res_cost > 0:
                conn.execute(
                    "UPDATE monthly_spend SET reserved_cost_usd = MAX(0.0, reserved_cost_usd - ?) WHERE utc_month = ?",
                    (res_cost, utc_month),
                )
                if analysis_id:
                    conn.execute(
                        "UPDATE analysis_spend SET reserved_cost_usd = MAX(0.0, reserved_cost_usd - ?) WHERE analysis_id = ?",
                        (res_cost, analysis_id),
                    )
            conn.execute("DELETE FROM reservations WHERE reservation_id = ?", (res_id,))

    # ------------------------------------------------------------------ #
    # Admission (atomic + fail-closed)
    # ------------------------------------------------------------------ #
    def check_and_reserve(
        self,
        request_id: str,
        estimated_input_tokens: int,
        max_output_tokens: int,
        operation: str,
        estimated_cost_usd: Optional[float] = None,
        analysis_id: Optional[str] = None,
    ) -> QuotaDecision:
        """Check budget/spend availability and atomically reserve capacity."""
        total_estimated = max(0, int(estimated_input_tokens)) + max(0, int(max_output_tokens))
        reserve_cost = max(0.0, float(estimated_cost_usd)) if estimated_cost_usd is not None else 0.0
        now = self._utc_now_iso()
        today = self._utc_date()
        month = self._utc_month()
        minute = self._utc_minute()

        with self._lock:
            try:
                conn = self._connect()
                conn.execute("BEGIN IMMEDIATE")

                self._reclaim_stale_reservations(conn)

                # Current daily usage.
                row = conn.execute(
                    "SELECT requests, tokens FROM quota_state WHERE utc_date = ?",
                    (today,),
                ).fetchone()
                current_requests = row["requests"] if row else 0
                current_tokens = row["tokens"] if row else 0

                # Active concurrent reservations.
                active = conn.execute(
                    "SELECT COUNT(*) AS c, COALESCE(SUM(estimated_tokens), 0) AS t FROM reservations"
                ).fetchone()
                active_count = active["c"] if active else 0
                active_tokens = active["t"] if active else 0

                # Per-minute usage.
                mrow = conn.execute(
                    "SELECT requests, tokens FROM rate_limits WHERE minute_bucket = ?",
                    (minute,),
                ).fetchone()
                minute_requests = mrow["requests"] if mrow else 0
                minute_tokens = mrow["tokens"] if mrow else 0

                # Monthly spend usage.
                srow = conn.execute(
                    "SELECT confirmed_cost_usd, reserved_cost_usd FROM monthly_spend WHERE utc_month = ?",
                    (month,),
                ).fetchone()
                monthly_confirmed = float(srow["confirmed_cost_usd"]) if srow else 0.0
                monthly_reserved = float(srow["reserved_cost_usd"]) if srow else 0.0

                # Per-analysis spend usage.
                analysis_confirmed = 0.0
                analysis_reserved = 0.0
                if analysis_id:
                    arow = conn.execute(
                        "SELECT confirmed_cost_usd, reserved_cost_usd FROM analysis_spend WHERE analysis_id = ?",
                        (analysis_id,),
                    ).fetchone()
                    if arow:
                        analysis_confirmed = float(arow["confirmed_cost_usd"])
                        analysis_reserved = float(arow["reserved_cost_usd"])

                remaining_monthly = (
                    max(0.0, self.monthly_spend_limit_usd - monthly_confirmed - monthly_reserved)
                    if self.monthly_spend_limit_usd is not None
                    else None
                )

                # --- Spend checks ---
                if (
                    self.per_request_spend_limit_usd is not None
                    and reserve_cost > self.per_request_spend_limit_usd
                ):
                    conn.execute("ROLLBACK")
                    return QuotaDecision(
                        allowed=False,
                        reason="per_request_spend_limit_exceeded",
                        remaining_requests=max(0, self.daily_request_budget - current_requests),
                        remaining_tokens=max(0, self.daily_token_budget - current_tokens),
                        remaining_monthly_spend_usd=remaining_monthly,
                    )

                if self.monthly_spend_limit_usd is not None and (
                    monthly_confirmed + monthly_reserved + reserve_cost > self.monthly_spend_limit_usd
                    or (
                        self.monthly_spend_limit_usd > 0
                        and monthly_confirmed + monthly_reserved >= self.monthly_spend_limit_usd
                    )
                    or self.monthly_spend_limit_usd <= 0
                ):
                    conn.execute("ROLLBACK")
                    return QuotaDecision(
                        allowed=False,
                        reason="monthly_spend_limit_exceeded",
                        remaining_requests=max(0, self.daily_request_budget - current_requests),
                        remaining_tokens=max(0, self.daily_token_budget - current_tokens),
                        remaining_monthly_spend_usd=0.0,
                        retry_after_seconds=86400.0,
                    )

                if (
                    self.per_analysis_spend_limit_usd is not None
                    and analysis_id
                    and (
                        analysis_confirmed + analysis_reserved + reserve_cost > self.per_analysis_spend_limit_usd
                        or (
                            self.per_analysis_spend_limit_usd > 0
                            and analysis_confirmed + analysis_reserved >= self.per_analysis_spend_limit_usd
                        )
                        or self.per_analysis_spend_limit_usd <= 0
                    )
                ):
                    conn.execute("ROLLBACK")
                    return QuotaDecision(
                        allowed=False,
                        reason="per_analysis_spend_limit_exceeded",
                        remaining_requests=max(0, self.daily_request_budget - current_requests),
                        remaining_tokens=max(0, self.daily_token_budget - current_tokens),
                        remaining_monthly_spend_usd=remaining_monthly,
                    )

                # --- Concurrency, daily & per-minute checks ---
                if active_count >= self.max_concurrent_requests:
                    conn.execute("ROLLBACK")
                    return QuotaDecision(
                        allowed=False,
                        reason="max_concurrent_requests_exceeded",
                        remaining_requests=max(0, self.max_concurrent_requests - active_count),
                        remaining_tokens=max(0, self.daily_token_budget - current_tokens),
                        remaining_monthly_spend_usd=remaining_monthly,
                        retry_after_seconds=5.0,
                    )

                if current_requests >= self.daily_request_budget:
                    conn.execute("ROLLBACK")
                    return QuotaDecision(
                        allowed=False,
                        reason="daily_request_budget_exceeded",
                        remaining_requests=0,
                        remaining_tokens=max(0, self.daily_token_budget - current_tokens),
                        remaining_monthly_spend_usd=remaining_monthly,
                        retry_after_seconds=86400.0,
                    )

                if current_tokens + total_estimated > self.daily_token_budget:
                    conn.execute("ROLLBACK")
                    return QuotaDecision(
                        allowed=False,
                        reason="daily_token_budget_exceeded",
                        remaining_requests=max(0, self.daily_request_budget - current_requests),
                        remaining_tokens=max(0, self.daily_token_budget - current_tokens),
                        remaining_monthly_spend_usd=remaining_monthly,
                        retry_after_seconds=86400.0,
                    )

                if minute_requests >= self.per_minute_request_limit:
                    conn.execute("ROLLBACK")
                    return QuotaDecision(
                        allowed=False,
                        reason="per_minute_request_limit_exceeded",
                        remaining_requests=0,
                        remaining_tokens=max(0, self.daily_token_budget - current_tokens),
                        remaining_monthly_spend_usd=remaining_monthly,
                        retry_after_seconds=60.0,
                    )

                if minute_tokens + total_estimated > self.per_minute_token_limit:
                    conn.execute("ROLLBACK")
                    return QuotaDecision(
                        allowed=False,
                        reason="per_minute_token_limit_exceeded",
                        remaining_requests=max(0, self.daily_request_budget - current_requests),
                        remaining_tokens=max(0, self.per_minute_token_limit - minute_tokens),
                        remaining_monthly_spend_usd=remaining_monthly,
                        retry_after_seconds=60.0,
                    )

                # --- Reserve atomically ---
                reservation_id = str(uuid.uuid4())
                expiry = datetime.now(timezone.utc) + timedelta(seconds=self.reservation_ttl_seconds)

                conn.execute(
                    """
                    INSERT INTO reservations
                    (reservation_id, request_id, estimated_tokens, reserved_cost_usd,
                     analysis_id, utc_month, created_at, expires_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        reservation_id,
                        request_id,
                        total_estimated,
                        reserve_cost,
                        analysis_id,
                        month,
                        now,
                        expiry.isoformat(),
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO quota_state (utc_date, requests, tokens)
                    VALUES (?, 1, ?)
                    ON CONFLICT(utc_date) DO UPDATE SET
                        requests = requests + 1,
                        tokens = tokens + ?
                    """,
                    (today, total_estimated, total_estimated),
                )
                conn.execute(
                    """
                    INSERT INTO rate_limits (minute_bucket, requests, tokens)
                    VALUES (?, 1, ?)
                    ON CONFLICT(minute_bucket) DO UPDATE SET
                        requests = requests + 1,
                        tokens = tokens + ?
                    """,
                    (minute, total_estimated, total_estimated),
                )
                conn.execute(
                    """
                    INSERT INTO monthly_spend (utc_month, confirmed_cost_usd, reserved_cost_usd, requests, tokens)
                    VALUES (?, 0.0, ?, 1, ?)
                    ON CONFLICT(utc_month) DO UPDATE SET
                        reserved_cost_usd = reserved_cost_usd + ?,
                        requests = requests + 1,
                        tokens = tokens + ?
                    """,
                    (month, reserve_cost, total_estimated, reserve_cost, total_estimated),
                )
                if analysis_id:
                    conn.execute(
                        """
                        INSERT INTO analysis_spend (analysis_id, confirmed_cost_usd, reserved_cost_usd, llm_calls, tokens)
                        VALUES (?, 0.0, ?, 1, ?)
                        ON CONFLICT(analysis_id) DO UPDATE SET
                            reserved_cost_usd = reserved_cost_usd + ?,
                            llm_calls = llm_calls + 1,
                            tokens = tokens + ?
                        """,
                        (analysis_id, reserve_cost, total_estimated, reserve_cost, total_estimated),
                    )
                conn.execute("COMMIT")

                return QuotaDecision(
                    allowed=True,
                    reservation_id=reservation_id,
                    remaining_requests=max(0, self.daily_request_budget - current_requests - 1),
                    remaining_tokens=max(0, self.daily_token_budget - current_tokens - total_estimated),
                    remaining_monthly_spend_usd=(
                        max(0.0, self.monthly_spend_limit_usd - monthly_confirmed - monthly_reserved - reserve_cost)
                        if self.monthly_spend_limit_usd is not None
                        else None
                    ),
                )
            except Exception as exc:  # noqa: BLE001 - fail closed on any verification error
                logger.error("Quota verification failed (failing closed): %s", exc)
                try:
                    if self._conn is not None:
                        self._conn.execute("ROLLBACK")
                except Exception:
                    pass
                return QuotaDecision(
                    allowed=False,
                    reason="quota_verification_failed",
                )

    # ------------------------------------------------------------------ #
    # Reconciliation
    # ------------------------------------------------------------------ #
    def reconcile(
        self,
        reservation_id: str,
        actual_input_tokens: int,
        actual_output_tokens: int,
        success: bool = True,
        error_category: Optional[str] = None,
        actual_cost_usd: Optional[float] = None,
        cost_status: str = "unknown",
    ) -> None:
        """Replace a reservation's estimated hold with actual usage and confirmed cost."""
        with self._lock:
            try:
                conn = self._connect()
                conn.execute("BEGIN IMMEDIATE")

                row = conn.execute(
                    "SELECT estimated_tokens, reserved_cost_usd, analysis_id, utc_month "
                    "FROM reservations WHERE reservation_id = ?",
                    (reservation_id,),
                ).fetchone()
                if row is None:
                    conn.execute("ROLLBACK")
                    return

                estimated = row["estimated_tokens"]
                reserved_cost = float(row["reserved_cost_usd"] or 0.0)
                analysis_id = row["analysis_id"]
                utc_month = row["utc_month"] or self._utc_month()
                actual = max(0, int(actual_input_tokens)) + max(0, int(actual_output_tokens))

                # Only confirmed provider-reported costs are added to confirmed_cost_usd.
                confirmed_delta = (
                    max(0.0, float(actual_cost_usd))
                    if cost_status == "confirmed" and actual_cost_usd is not None
                    else 0.0
                )

                today = self._utc_date()
                minute = self._utc_minute()

                conn.execute(
                    "UPDATE quota_state SET tokens = MAX(0, tokens - ? + ?) WHERE utc_date = ?",
                    (estimated, actual, today),
                )
                conn.execute(
                    "UPDATE rate_limits SET tokens = MAX(0, tokens - ? + ?) WHERE minute_bucket = ?",
                    (estimated, actual, minute),
                )
                conn.execute(
                    """
                    UPDATE monthly_spend
                    SET reserved_cost_usd = MAX(0.0, reserved_cost_usd - ?),
                        confirmed_cost_usd = confirmed_cost_usd + ?,
                        tokens = MAX(0, tokens - ? + ?)
                    WHERE utc_month = ?
                    """,
                    (reserved_cost, confirmed_delta, estimated, actual, utc_month),
                )
                if analysis_id:
                    conn.execute(
                        """
                        UPDATE analysis_spend
                        SET reserved_cost_usd = MAX(0.0, reserved_cost_usd - ?),
                            confirmed_cost_usd = confirmed_cost_usd + ?,
                            tokens = MAX(0, tokens - ? + ?)
                        WHERE analysis_id = ?
                        """,
                        (reserved_cost, confirmed_delta, estimated, actual, analysis_id),
                    )

                conn.execute("DELETE FROM reservations WHERE reservation_id = ?", (reservation_id,))
                conn.execute("COMMIT")
            except Exception as exc:  # noqa: BLE001
                logger.error("Quota reconcile failed: %s", exc)
                try:
                    if self._conn is not None:
                        self._conn.execute("ROLLBACK")
                except Exception:
                    pass

    # ------------------------------------------------------------------ #
    # Usage summary & events
    # ------------------------------------------------------------------ #
    def get_usage_summary(self) -> Dict[str, object]:
        """Return current budget status, today's usage, and monthly spend."""
        with self._lock:
            conn = self._connect()
            today = self._utc_date()
            month = self._utc_month()

            row = conn.execute(
                "SELECT requests, tokens FROM quota_state WHERE utc_date = ?",
                (today,),
            ).fetchone()
            current_requests = row["requests"] if row else 0
            current_tokens = row["tokens"] if row else 0

            active = conn.execute(
                "SELECT COUNT(*) AS c, COALESCE(SUM(estimated_tokens), 0) AS t FROM reservations"
            ).fetchone()
            active_count = active["c"] if active else 0
            active_tokens = active["t"] if active else 0

            srow = conn.execute(
                "SELECT confirmed_cost_usd, reserved_cost_usd FROM monthly_spend WHERE utc_month = ?",
                (month,),
            ).fetchone()
            monthly_confirmed = float(srow["confirmed_cost_usd"]) if srow else 0.0
            monthly_reserved = float(srow["reserved_cost_usd"]) if srow else 0.0

            return {
                "utc_date": today,
                "utc_month": month,
                "daily_request_budget": self.daily_request_budget,
                "daily_token_budget": self.daily_token_budget,
                "requests_today": current_requests,
                "tokens_today": current_tokens,
                "active_reservations": active_count,
                "active_reserved_tokens": active_tokens,
                "remaining_requests": max(0, self.daily_request_budget - current_requests),
                "remaining_tokens": max(0, self.daily_token_budget - current_tokens),
                "max_concurrent_requests": self.max_concurrent_requests,
                "per_minute_request_limit": self.per_minute_request_limit,
                "per_minute_token_limit": self.per_minute_token_limit,
                "monthly_spend_limit_usd": self.monthly_spend_limit_usd,
                "monthly_confirmed_cost_usd": round(monthly_confirmed, 8),
                "monthly_reserved_cost_usd": round(monthly_reserved, 8),
                "remaining_monthly_spend_usd": (
                    round(max(0.0, self.monthly_spend_limit_usd - monthly_confirmed - monthly_reserved), 8)
                    if self.monthly_spend_limit_usd is not None
                    else None
                ),
                "per_request_spend_limit_usd": self.per_request_spend_limit_usd,
                "per_analysis_spend_limit_usd": self.per_analysis_spend_limit_usd,
            }

    def record_usage(self, record: UsageRecord) -> None:
        """Persist a usage record for telemetry (append-only)."""
        with self._lock:
            conn = self._connect()
            conn.execute(
                """
                INSERT INTO usage_events
                (timestamp_utc, request_id, provider, model, operation, repo_id,
                 analysis_id, input_tokens, output_tokens, total_tokens,
                 confirmed_cost_usd, cost_status, retries, ttft_ms,
                 total_latency_ms, success, error_category)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.timestamp_utc,
                    record.request_id,
                    record.provider,
                    record.model,
                    record.operation,
                    record.repo_id,
                    record.analysis_id,
                    record.input_tokens,
                    record.output_tokens,
                    record.total_tokens,
                    record.confirmed_cost_usd,
                    record.cost_status,
                    record.retries,
                    record.ttft_ms,
                    record.total_latency_ms,
                    1 if record.success else 0,
                    record.error_category,
                ),
            )

    def get_recent_usage(self, limit: int = 100) -> list[Dict[str, object]]:
        """Return the most recent usage events."""
        with self._lock:
            conn = self._connect()
            rows = conn.execute(
                "SELECT * FROM usage_events ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]
