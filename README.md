# PulseOps AI

PulseOps AI is a lightweight incident triage and knowledge automation platform built in pure Python 3. It ingests operational incident logs and runbooks into a local SQLite warehouse, indexes them with TF-IDF cosine search, and runs a bounded multi-step agent loop to generate grounded remediation recommendations.

I built this project to keep the entire stack transparent and dependency-free—no heavy frameworks or external vector databases required to run locally, while still supporting Gemini or OpenAI APIs and Docker deployment out of the box.

## What It Does

- **Incident & Runbook ETL (`src/data_pipeline.py`)**: Validates and normalizes incoming JSON incident payloads, deduplicates records using SHA-256 content hashes, tracks batch lineage in SQLite, and exports curated reports as RFC-4180 CSV.
- **TF-IDF Retrieval (`src/ml_retriever.py`)**: Builds an in-memory smoothed TF-IDF vector index over incidents and runbooks and ranks matches with L2-normalized cosine similarity.
- **Agentic Triage Loop (`src/agent.py`)**: Executes a bounded **Plan → Tool Call → Synthesize → Verify** workflow using registered tools (`search_knowledge_base`, `query_warehouse_metrics`, `evaluate_sla_policy`), enforces a max-step cap and citation groundedness check, and logs every step trace to SQLite.
- **LLM Adapter (`src/llm_client.py`)**: Uses `GEMINI_API_KEY` or `OPENAI_API_KEY` when provided for structured JSON synthesis, and falls back to deterministic local synthesis when running offline.
- **REST API & Dashboard (`src/server.py`, `web/index.html`)**: Multi-threaded HTTP server with structured JSON request logs, p95 latency metrics, and a browser UI for running triage queries and inspecting agent traces.
- **Container & CI Ready (`Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml`)**: Non-root container image with health checks, persistent volume config, and automated GitHub Actions tests.

## Project Structure

```text
├── data/
│   ├── sample_incidents.json     # Seed enterprise incident records
│   └── sample_runbooks.json      # Operational remediation runbooks
├── src/
│   ├── config.py                 # Environment configuration
│   ├── data_pipeline.py          # ETL ingestion, SQLite warehouse, CSV export
│   ├── ml_retriever.py           # TF-IDF vectorizer and cosine search
│   ├── llm_client.py             # Gemini / OpenAI / offline synthesis client
│   ├── agent.py                  # Multi-step agent orchestrator & guardrails
│   ├── telemetry.py              # JSON logger and latency metrics
│   └── server.py                 # ThreadingHTTPServer REST API & wiring
├── web/
│   └── index.html                # Ops dashboard UI
├── tests/
│   └── test_platform.py          # Unit and live HTTP integration tests
├── Dockerfile
├── docker-compose.yml
├── run.sh
└── test.sh
```

## Getting Started

### Prerequisites

- Python 3.11+ (uses only the Python standard library)

### Run Locally

```bash
./run.sh
```

Then open `http://127.0.0.1:8080` in your browser.

To use a live LLM instead of the offline fallback, copy `.env.example` to `.env` (or export the variable in your shell):

```bash
export GEMINI_API_KEY="your-key-here"
./run.sh
```

### Run Tests

```bash
./test.sh
```

### Run with Docker

```bash
cp .env.example .env
docker compose up --build
```

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Interactive triage & telemetry dashboard |
| `GET` | `/api/health` | Service health check and index count |
| `GET` | `/api/metrics` | Request latency (`avg`, `p95`) and warehouse KPIs |
| `POST` | `/api/etl/ingest` | Validate, deduplicate, and ingest incident records |
| `GET` | `/api/analytics/summary` | Aggregated incident counts and MTTR by service |
| `GET` | `/api/analytics/export.csv` | Download incident warehouse data as CSV |
| `POST` | `/api/agent/run` | Run multi-step incident triage (`{"query": "..."}`) |
| `GET` | `/api/agent/runs` | List recent agent runs with execution traces |
