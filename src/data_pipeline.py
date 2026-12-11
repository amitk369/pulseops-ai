"""Data Engineering module: ETL pipeline, SQLite warehouse, and CSV export."""

import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import threading


VALID_SEVERITIES = {"P1", "P2", "P3", "P4"}


class DataWarehouse:
    """SQLite-backed analytical warehouse with idempotent ETL ingestion."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS incidents (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    service TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    symptoms TEXT NOT NULL,
                    resolution TEXT NOT NULL,
                    mttr_minutes INTEGER NOT NULL,
                    content_hash TEXT UNIQUE NOT NULL,
                    ingested_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS runbooks (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    service TEXT NOT NULL,
                    steps_json TEXT NOT NULL,
                    ingested_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS etl_batches (
                    batch_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source TEXT NOT NULL,
                    records_received INTEGER NOT NULL,
                    records_inserted INTEGER NOT NULL,
                    records_deduplicated INTEGER NOT NULL,
                    records_rejected INTEGER NOT NULL,
                    executed_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS agent_runs (
                    run_id TEXT PRIMARY KEY,
                    query TEXT NOT NULL,
                    intent TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    guardrail_passed INTEGER NOT NULL,
                    latency_ms REAL NOT NULL,
                    response_json TEXT NOT NULL,
                    trace_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    @staticmethod
    def _compute_hash(record: dict) -> str:
        canonical = "|".join(
            [
                str(record.get("id", "")).strip().upper(),
                str(record.get("title", "")).strip().lower(),
                str(record.get("service", "")).strip().lower(),
                str(record.get("symptoms", "")).strip().lower(),
            ]
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @staticmethod
    def _validate_and_normalize_incident(raw: dict) -> tuple[dict | None, str | None]:
        """Data quality check and normalization during ETL Transform phase."""
        required = ("id", "title", "service", "severity", "symptoms", "resolution")
        for field in required:
            if not str(raw.get(field, "")).strip():
                return None, f"missing required field '{field}'"

        severity = str(raw["severity"]).strip().upper()
        if severity not in VALID_SEVERITIES:
            return None, f"invalid severity '{severity}'"

        try:
            mttr = int(raw.get("mttr_minutes", 30))
            if mttr < 0:
                return None, "negative mttr_minutes"
        except (TypeError, ValueError):
            return None, "non-integer mttr_minutes"

        ts = str(raw.get("timestamp") or datetime.now(timezone.utc).isoformat()).strip()
        normalized = {
            "id": str(raw["id"]).strip().upper(),
            "title": " ".join(str(raw["title"]).split()),
            "service": str(raw["service"]).strip().lower(),
            "severity": severity,
            "timestamp": ts,
            "symptoms": " ".join(str(raw["symptoms"]).split()),
            "resolution": " ".join(str(raw["resolution"]).split()),
            "mttr_minutes": mttr,
        }
        return normalized, None

    def ingest_incidents(self, records: list[dict], source: str = "api") -> dict:
        """Execute Extract-Transform-Load with SHA-256 deduplication and lineage."""
        inserted = 0
        deduplicated = 0
        rejected = 0
        rejection_reasons: list[str] = []
        now = datetime.now(timezone.utc).isoformat()

        with self._lock, self._connect() as conn:
            for idx, raw in enumerate(records):
                if not isinstance(raw, dict):
                    rejected += 1
                    rejection_reasons.append(f"row {idx}: expected object")
                    continue
                norm, err = self._validate_and_normalize_incident(raw)
                if err or norm is None:
                    rejected += 1
                    rejection_reasons.append(f"row {idx}: {err}")
                    continue

                content_hash = self._compute_hash(norm)
                existing = conn.execute(
                    "SELECT id FROM incidents WHERE id = ? OR content_hash = ?",
                    (norm["id"], content_hash),
                ).fetchone()
                if existing:
                    deduplicated += 1
                    continue

                conn.execute(
                    """
                    INSERT INTO incidents
                    (id, title, service, severity, timestamp, symptoms, resolution, mttr_minutes, content_hash, ingested_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        norm["id"],
                        norm["title"],
                        norm["service"],
                        norm["severity"],
                        norm["timestamp"],
                        norm["symptoms"],
                        norm["resolution"],
                        norm["mttr_minutes"],
                        content_hash,
                        now,
                    ),
                )
                inserted += 1

            conn.execute(
                """
                INSERT INTO etl_batches
                (source, records_received, records_inserted, records_deduplicated, records_rejected, executed_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (source, len(records), inserted, deduplicated, rejected, now),
            )

        return {
            "source": source,
            "records_received": len(records),
            "records_inserted": inserted,
            "records_deduplicated": deduplicated,
            "records_rejected": rejected,
            "rejection_reasons": rejection_reasons,
            "executed_at": now,
        }

    def ingest_runbooks(self, runbooks: list[dict]) -> int:
        """Load or refresh operational runbooks into the knowledge table."""
        now = datetime.now(timezone.utc).isoformat()
        loaded = 0
        with self._lock, self._connect() as conn:
            for rb in runbooks:
                if not rb.get("id") or not rb.get("title"):
                    continue
                conn.execute(
                    """
                    INSERT OR REPLACE INTO runbooks (id, title, service, steps_json, ingested_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        str(rb["id"]).strip(),
                        str(rb["title"]).strip(),
                        str(rb.get("service", "general")).strip().lower(),
                        json.dumps(rb.get("steps", [])),
                        now,
                    ),
                )
                loaded += 1
        return loaded

    def bootstrap_samples(self, incidents_path: str, runbooks_path: str) -> dict:
        """Seed sample enterprise dataset once if warehouse is empty."""
        with self._lock, self._connect() as conn:
            count = conn.execute("SELECT COUNT(*) FROM incidents").fetchone()[0]
        if count > 0:
            return {"bootstrapped": False, "existing_incidents": count}

        incidents = json.loads(Path(incidents_path).read_text(encoding="utf-8"))
        runbooks = json.loads(Path(runbooks_path).read_text(encoding="utf-8"))
        etl_report = self.ingest_incidents(incidents, source="bootstrap_seed")
        rb_count = self.ingest_runbooks(runbooks)
        return {"bootstrapped": True, "etl": etl_report, "runbooks_loaded": rb_count}

    def list_documents_for_index(self) -> list[dict]:
        """Return unified incident + runbook documents for ML vector indexing."""
        docs: list[dict] = []
        with self._lock, self._connect() as conn:
            for row in conn.execute("SELECT * FROM incidents"):
                docs.append(
                    {
                        "doc_id": row["id"],
                        "doc_type": "incident",
                        "service": row["service"],
                        "severity": row["severity"],
                        "title": row["title"],
                        "text": f"{row['title']} {row['service']} {row['severity']} {row['symptoms']} {row['resolution']}",
                        "resolution": row["resolution"],
                        "mttr_minutes": row["mttr_minutes"],
                    }
                )
            for row in conn.execute("SELECT * FROM runbooks"):
                steps = json.loads(row["steps_json"])
                docs.append(
                    {
                        "doc_id": row["id"],
                        "doc_type": "runbook",
                        "service": row["service"],
                        "severity": "RUNBOOK",
                        "title": row["title"],
                        "text": f"{row['title']} {row['service']} {' '.join(steps)}",
                        "resolution": " | ".join(steps),
                        "mttr_minutes": 0,
                    }
                )
        return docs

    def get_analytics_summary(self) -> dict:
        """Compute warehouse aggregations by service and severity."""
        with self._lock, self._connect() as conn:
            totals = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_incidents,
                    ROUND(AVG(mttr_minutes), 1) AS avg_mttr_minutes,
                    SUM(CASE WHEN severity = 'P1' THEN 1 ELSE 0 END) AS p1_count
                FROM incidents
                """
            ).fetchone()
            by_service = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT service, COUNT(*) AS count, ROUND(AVG(mttr_minutes), 1) AS avg_mttr
                    FROM incidents
                    GROUP BY service
                    ORDER BY count DESC, service ASC
                    """
                ).fetchall()
            ]
            recent_batches = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM etl_batches ORDER BY batch_id DESC LIMIT 5"
                ).fetchall()
            ]
            runbook_count = conn.execute("SELECT COUNT(*) FROM runbooks").fetchone()[0]
            agent_run_count = conn.execute("SELECT COUNT(*) FROM agent_runs").fetchone()[0]

        return {
            "total_incidents": totals["total_incidents"] or 0,
            "avg_mttr_minutes": totals["avg_mttr_minutes"] or 0.0,
            "p1_count": totals["p1_count"] or 0,
            "total_runbooks": runbook_count,
            "total_agent_runs": agent_run_count,
            "by_service": by_service,
            "recent_etl_batches": recent_batches,
        }

    def export_incidents_csv(self) -> str:
        """Export curated warehouse records as RFC-4180 CSV."""
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            ["id", "title", "service", "severity", "timestamp", "mttr_minutes", "symptoms", "resolution"]
        )
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT id, title, service, severity, timestamp, mttr_minutes, symptoms, resolution FROM incidents ORDER BY timestamp DESC"
            ).fetchall()
            for r in rows:
                writer.writerow(
                    [r["id"], r["title"], r["service"], r["severity"], r["timestamp"], r["mttr_minutes"], r["symptoms"], r["resolution"]]
                )
        return buf.getvalue()

    def save_agent_run(
        self,
        run_id: str,
        query: str,
        intent: str,
        confidence: float,
        guardrail_passed: bool,
        latency_ms: float,
        response: dict,
        trace: list[dict],
    ) -> None:
        """Persist full Agentic AI execution audit trail."""
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO agent_runs
                (run_id, query, intent, confidence, guardrail_passed, latency_ms, response_json, trace_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    query,
                    intent,
                    confidence,
                    1 if guardrail_passed else 0,
                    round(latency_ms, 2),
                    json.dumps(response),
                    json.dumps(trace),
                    now,
                ),
            )

    def list_agent_runs(self, limit: int = 10) -> list[dict]:
        """Fetch recent audited agent runs."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT run_id, query, intent, confidence, guardrail_passed, latency_ms, response_json, trace_json, created_at
                FROM agent_runs
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        results = []
        for r in rows:
            results.append(
                {
                    "run_id": r["run_id"],
                    "query": r["query"],
                    "intent": r["intent"],
                    "confidence": r["confidence"],
                    "guardrail_passed": bool(r["guardrail_passed"]),
                    "latency_ms": r["latency_ms"],
                    "response": json.loads(r["response_json"]),
                    "trace": json.loads(r["trace_json"]),
                    "created_at": r["created_at"],
                }
            )
        return results

    def health_check(self) -> bool:
        """Verify SQLite warehouse connectivity."""
        with self._lock, self._connect() as conn:
            conn.execute("SELECT 1").fetchone()
        return True
