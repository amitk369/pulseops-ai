"""Automated unit and live HTTP integration tests for PulseOps AI."""

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

from src.config import AppConfig
from src.data_pipeline import DataWarehouse
from src.ml_retriever import TfIdfVectorIndex
from src.server import PlatformContainer, create_server


class PulseOpsUnitTests(unittest.TestCase):
    """Unit tests for Data ETL, ML Vector Search, and Warehouse Export."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = f"{self.tmpdir.name}/test_unit.db"
        self.wh = DataWarehouse(self.db_path)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_etl_deduplication_and_validation(self) -> None:
        records = [
            {
                "id": "INC-901",
                "title": "Redis  timeout   on session store",
                "service": "Auth-Gateway",
                "severity": "p1",
                "symptoms": "Timeout connecting to Redis cluster",
                "resolution": "Increase timeout and add failover replica",
                "mttr_minutes": 15,
            },
            # Duplicate by ID/hash
            {
                "id": "INC-901",
                "title": "Redis timeout on session store",
                "service": "auth-gateway",
                "severity": "P1",
                "symptoms": "Timeout connecting to Redis cluster",
                "resolution": "Increase timeout and add failover replica",
                "mttr_minutes": 15,
            },
            # Invalid severity
            {
                "id": "INC-902",
                "title": "Bad record",
                "service": "api",
                "severity": "P9",
                "symptoms": "x",
                "resolution": "y",
            },
        ]
        report = self.wh.ingest_incidents(records, source="unit_test")
        self.assertEqual(report["records_inserted"], 1)
        self.assertEqual(report["records_deduplicated"], 1)
        self.assertEqual(report["records_rejected"], 1)

        csv_text = self.wh.export_incidents_csv()
        self.assertIn("INC-901", csv_text)
        self.assertIn("auth-gateway", csv_text)

    def test_tfidf_cosine_ranking(self) -> None:
        docs = [
            {
                "doc_id": "D1",
                "doc_type": "incident",
                "service": "ml-inference",
                "severity": "P1",
                "title": "Kubernetes Pod OOMKilled",
                "text": "kubernetes pod oomkilled memory limit batch inference exit 137",
                "resolution": "Increase memory limit and chunk batches",
            },
            {
                "doc_id": "D2",
                "doc_type": "incident",
                "service": "checkout-api",
                "severity": "P2",
                "title": "PostgreSQL slow query",
                "text": "postgresql connection pool index checkout latency",
                "resolution": "Add composite index",
            },
        ]
        idx = TfIdfVectorIndex()
        idx.fit(docs)
        hits = idx.search("pod oomkilled memory kubernetes", top_k=2)
        self.assertGreaterEqual(len(hits), 1)
        self.assertEqual(hits[0]["doc_id"], "D1")
        self.assertGreater(hits[0]["similarity"], 0.2)

    def test_agent_workflow_and_guardrails_in_process(self) -> None:
        cfg = AppConfig(db_path=self.db_path)
        container = PlatformContainer(cfg)
        result = container.agent.run("Kubernetes ML inference pod OOMKilled exit 137")
        self.assertTrue(result["guardrail_passed"])
        self.assertEqual(result["intent"], "incident_triage")
        self.assertGreaterEqual(len(result["trace"]), 4)
        self.assertTrue(any(d["doc_id"] == "INC-105" for d in result["retrieved_evidence"]))
        self.assertIn("INC-105", result["synthesis"]["citations"])


class PulseOpsIntegrationTests(unittest.TestCase):
    """End-to-end live HTTP server tests across all 5 engineering layers."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        cfg = AppConfig(
            host="127.0.0.1",
            port=0,  # OS assigns free ephemeral port
            db_path=f"{self.tmpdir.name}/test_int.db",
        )
        self.server, self.container = create_server(cfg)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.tmpdir.cleanup()

    def _request(self, method: str, path: str, payload: dict | None = None) -> tuple[int, str]:
        url = f"http://127.0.0.1:{self.port}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if payload is not None else {}
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            with exc:
                return exc.code, exc.read().decode("utf-8")

    def test_health_and_bootstrapped_analytics(self) -> None:
        status, body = self._request("GET", "/api/health")
        self.assertEqual(status, 200)
        data = json.loads(body)
        self.assertEqual(data["status"], "UP")
        self.assertGreaterEqual(data["indexed_documents"], 9)

    def test_etl_ingest_then_agent_triage_and_audit(self) -> None:
        # 1. Ingest a new cloud incident via ETL endpoint
        status, body = self._request(
            "POST",
            "/api/etl/ingest",
            {
                "records": [
                    {
                        "id": "INC-555",
                        "title": "S3 Parquet partition compaction failure",
                        "service": "data-lake",
                        "severity": "P2",
                        "symptoms": "Spark job failed writing Parquet partitions due to small file explosion",
                        "resolution": "Enable Z-order compaction and coalesce output partitions to 128MB",
                        "mttr_minutes": 29,
                    }
                ]
            },
        )
        self.assertEqual(status, 201)
        ingest_report = json.loads(body)
        self.assertEqual(ingest_report["records_inserted"], 1)

        # 2. Ask the Agentic AI workflow about the newly ingested incident
        status, body = self._request(
            "POST",
            "/api/agent/run",
            {"query": "Spark S3 Parquet compaction small file explosion"},
        )
        self.assertEqual(status, 200)
        agent_res = json.loads(body)
        self.assertTrue(agent_res["guardrail_passed"])
        self.assertEqual(agent_res["retrieved_evidence"][0]["doc_id"], "INC-555")
        self.assertIn("INC-555", agent_res["synthesis"]["citations"])
        self.assertGreaterEqual(len(agent_res["trace"]), 4)

        # 3. Verify run was audited and platform metrics updated
        status, body = self._request("GET", "/api/agent/runs")
        self.assertEqual(status, 200)
        runs = json.loads(body)["runs"]
        self.assertEqual(runs[0]["run_id"], agent_res["run_id"])

        status, body = self._request("GET", "/api/metrics")
        self.assertEqual(status, 200)
        metrics = json.loads(body)
        self.assertEqual(metrics["platform"]["agent_runs"], 1)
        self.assertEqual(metrics["platform"]["etl_batches"], 1)

    def test_validation_and_error_handling(self) -> None:
        status, _ = self._request("POST", "/api/agent/run", {"query": "   "})
        self.assertEqual(status, 400)

        status, _ = self._request("GET", "/api/unknown")
        self.assertEqual(status, 404)


if __name__ == "__main__":
    unittest.main()
