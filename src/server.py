"""Software & Platform Engineering module: Threaded HTTP REST server and app wiring."""

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import signal
import sys
import time
from urllib.parse import urlparse

from src.agent import EnterpriseOpsAgent
from src.config import AppConfig, BASE_DIR
from src.data_pipeline import DataWarehouse
from src.llm_client import LlmClient
from src.ml_retriever import TfIdfVectorIndex
from src.telemetry import PlatformMetrics, log_event


class PlatformContainer:
    """Dependency container wiring Data, ML, Agentic AI, and Telemetry layers."""

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or AppConfig()
        self.metrics = PlatformMetrics()
        self.warehouse = DataWarehouse(self.config.db_path)
        self.retriever = TfIdfVectorIndex()
        self.llm_client = LlmClient(self.config)
        self.agent = EnterpriseOpsAgent(
            config=self.config,
            warehouse=self.warehouse,
            retriever=self.retriever,
            llm_client=self.llm_client,
        )
        self.bootstrap()

    def bootstrap(self) -> dict:
        """Seed initial enterprise dataset if empty and build ML vector index."""
        report = self.warehouse.bootstrap_samples(
            self.config.sample_incidents_path,
            self.config.sample_runbooks_path,
        )
        self.refresh_index()
        return report

    def refresh_index(self) -> int:
        """Rebuild TF-IDF vector index from warehouse documents."""
        docs = self.warehouse.list_documents_for_index()
        self.retriever.fit(docs)
        return len(docs)


def make_handler(container: PlatformContainer):
    """Create HTTP handler bound to the platform dependency container."""
    web_index = Path(BASE_DIR / "web" / "index.html")

    class RequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            # Suppress default stderr logger in favor of structured JSON telemetry
            return

        def _send_json(self, status: int, payload: object) -> None:
            body = json.dumps(payload, indent=2).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def _send_text(self, status: int, content_type: str, text: str, filename: str | None = None) -> None:
            body = text.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            if filename:
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> tuple[dict | list | None, str | None]:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return None, "Invalid Content-Length header"
            if length <= 0:
                return None, "Request body is required"
            raw = self.rfile.read(length)
            try:
                return json.loads(raw.decode("utf-8")), None
            except json.JSONDecodeError as exc:
                return None, f"Invalid JSON payload: {exc.msg}"

        def do_OPTIONS(self) -> None:  # noqa: N802
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            t0 = time.perf_counter()
            path = urlparse(self.path).path
            is_err = False
            try:
                if path == "/":
                    html = web_index.read_text(encoding="utf-8")
                    self._send_text(HTTPStatus.OK, "text/html; charset=utf-8", html)
                elif path == "/api/health":
                    db_ok = container.warehouse.health_check()
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "status": "UP" if db_ok else "DEGRADED",
                            "app": container.config.app_name,
                            "env": container.config.app_env,
                            "llm_provider": container.llm_client.active_provider,
                            "indexed_documents": len(container.retriever.docs),
                        },
                    )
                elif path == "/api/metrics":
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "platform": container.metrics.snapshot(),
                            "warehouse": container.warehouse.get_analytics_summary(),
                        },
                    )
                elif path == "/api/analytics/summary":
                    self._send_json(HTTPStatus.OK, container.warehouse.get_analytics_summary())
                elif path == "/api/analytics/export.csv":
                    csv_data = container.warehouse.export_incidents_csv()
                    self._send_text(
                        HTTPStatus.OK,
                        "text/csv; charset=utf-8",
                        csv_data,
                        filename="pulseops_incidents.csv",
                    )
                elif path == "/api/agent/runs":
                    self._send_json(HTTPStatus.OK, {"runs": container.warehouse.list_agent_runs(limit=10)})
                else:
                    is_err = True
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Route '{path}' not found"})
            except Exception as exc:  # noqa: BLE001
                is_err = True
                log_event("http_error", method="GET", path=path, error=str(exc))
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "Internal server error"})
            finally:
                latency = (time.perf_counter() - t0) * 1000
                container.metrics.record_request(latency, is_error=is_err)
                log_event("http_request", method="GET", path=path, latency_ms=round(latency, 2))

        def do_POST(self) -> None:  # noqa: N802
            t0 = time.perf_counter()
            path = urlparse(self.path).path
            is_err = False
            try:
                body, err = self._read_json_body()
                if err:
                    is_err = True
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": err})
                    return

                if path == "/api/etl/ingest":
                    records = body.get("records") if isinstance(body, dict) else body
                    if not isinstance(records, list):
                        is_err = True
                        self._send_json(
                            HTTPStatus.BAD_REQUEST,
                            {"error": "Expected a JSON list or {'records': [...] }"},
                        )
                        return
                    report = container.warehouse.ingest_incidents(records, source="api_ingest")
                    indexed_count = container.refresh_index()
                    container.metrics.record_etl_batch()
                    report["indexed_documents"] = indexed_count
                    self._send_json(HTTPStatus.CREATED, report)

                elif path == "/api/agent/run":
                    if not isinstance(body, dict) or not str(body.get("query", "")).strip():
                        is_err = True
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Field 'query' is required"})
                        return
                    result = container.agent.run(str(body["query"]))
                    container.metrics.record_agent_run()
                    self._send_json(HTTPStatus.OK, result)

                else:
                    is_err = True
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Route '{path}' not found"})
            except ValueError as exc:
                is_err = True
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                is_err = True
                log_event("http_error", method="POST", path=path, error=str(exc))
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "Internal server error"})
            finally:
                latency = (time.perf_counter() - t0) * 1000
                container.metrics.record_request(latency, is_error=is_err)
                log_event("http_request", method="POST", path=path, latency_ms=round(latency, 2))

    return RequestHandler


def create_server(config: AppConfig | None = None) -> tuple[ThreadingHTTPServer, PlatformContainer]:
    """Instantiate server and container (reusable by tests and entrypoint)."""
    container = PlatformContainer(config)
    server = ThreadingHTTPServer(
        (container.config.host, container.config.port),
        make_handler(container),
    )
    return server, container


def main() -> None:
    """Start the PulseOps AI platform server with graceful SIGINT/SIGTERM handling."""
    server, container = create_server()
    host, port = server.server_address

    def _shutdown(_signum: int, _frame: object) -> None:
        log_event("server_stopping", host=host, port=port)
        server.shutdown()
        server.server_close()
        sys.exit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    log_event(
        "server_started",
        host=host,
        port=port,
        env=container.config.app_env,
        provider=container.llm_client.active_provider,
        indexed_docs=len(container.retriever.docs),
    )
    print(f"PulseOps AI running at http://127.0.0.1:{port} (provider={container.llm_client.active_provider})")
    server.serve_forever()


if __name__ == "__main__":
    main()
