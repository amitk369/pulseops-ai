"""Structured JSON logging and thread-safe platform observability metrics."""

from datetime import datetime, timezone
import json
import sys
import threading


class PlatformMetrics:
    """Thread-safe observability counters and latency percentile tracker."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.total_requests = 0
        self.total_errors = 0
        self.agent_runs = 0
        self.etl_batches = 0
        self.latencies_ms: list[float] = []

    def record_request(self, latency_ms: float, is_error: bool = False) -> None:
        """Record an HTTP request latency and error state."""
        with self._lock:
            self.total_requests += 1
            if is_error:
                self.total_errors += 1
            self.latencies_ms.append(round(latency_ms, 2))
            if len(self.latencies_ms) > 500:
                self.latencies_ms = self.latencies_ms[-500:]

    def record_agent_run(self) -> None:
        """Increment executed agent workflow counter."""
        with self._lock:
            self.agent_runs += 1

    def record_etl_batch(self) -> None:
        """Increment ETL ingestion batch counter."""
        with self._lock:
            self.etl_batches += 1

    def snapshot(self) -> dict:
        """Return a consistent metrics snapshot including avg and p95 latency."""
        with self._lock:
            samples = sorted(self.latencies_ms)
            count = len(samples)
            avg_ms = round(sum(samples) / count, 2) if count else 0.0
            p95_idx = min(count - 1, int(0.95 * count)) if count else 0
            p95_ms = samples[p95_idx] if count else 0.0
            return {
                "total_requests": self.total_requests,
                "total_errors": self.total_errors,
                "agent_runs": self.agent_runs,
                "etl_batches": self.etl_batches,
                "avg_latency_ms": avg_ms,
                "p95_latency_ms": p95_ms,
            }


def log_event(event: str, **fields: object) -> None:
    """Emit a single-line structured JSON log for cloud log aggregators."""
    payload = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "event": event,
        **fields,
    }
    print(json.dumps(payload, default=str), file=sys.stdout, flush=True)
