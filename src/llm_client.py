"""LLM adapter supporting live Gemini/OpenAI APIs with deterministic offline fallback."""

import json
import urllib.error
import urllib.request

from src.config import AppConfig


class LlmClient:
    """Structured-output synthesis client for Agentic AI workflows."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config

    @property
    def active_provider(self) -> str:
        if self.config.gemini_api_key:
            return "gemini"
        if self.config.openai_api_key:
            return "openai"
        return "local-deterministic"

    def synthesize_triage(
        self,
        query: str,
        intent: str,
        retrieved_docs: list[dict],
        analytics: dict,
    ) -> dict:
        """Produce a structured JSON incident triage plan using LLM or local fallback."""
        if self.config.gemini_api_key:
            live = self._call_gemini(query, intent, retrieved_docs, analytics)
            if live is not None:
                live["provider"] = "gemini"
                return live

        if self.config.openai_api_key:
            live = self._call_openai(query, intent, retrieved_docs, analytics)
            if live is not None:
                live["provider"] = "openai"
                return live

        return self._deterministic_synthesis(query, intent, retrieved_docs, analytics)

    def _build_prompt(
        self, query: str, intent: str, retrieved_docs: list[dict], analytics: dict
    ) -> str:
        context_block = json.dumps(retrieved_docs, indent=2)
        metrics_block = json.dumps(
            {
                "total_incidents": analytics.get("total_incidents"),
                "avg_mttr_minutes": analytics.get("avg_mttr_minutes"),
                "p1_count": analytics.get("p1_count"),
            }
        )
        return (
            "You are an Enterprise SRE & AI Platform Triage Agent.\n"
            "Return ONLY valid JSON with keys: summary, recommended_actions (list of strings), "
            "citations (list of doc_ids from context), estimated_severity (P1|P2|P3).\n"
            f"Query: {query}\nIntent: {intent}\nWarehouse Metrics: {metrics_block}\n"
            f"Retrieved Evidence:\n{context_block}\n"
        )

    def _call_gemini(
        self, query: str, intent: str, retrieved_docs: list[dict], analytics: dict
    ) -> dict | None:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.config.llm_model}:generateContent?key={self.config.gemini_api_key}"
        )
        body = {
            "contents": [{"parts": [{"text": self._build_prompt(query, intent, retrieved_docs, analytics)}]}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0.2},
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=12) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                text = data["candidates"][0]["content"]["parts"][0]["text"]
                return json.loads(text)
        except (urllib.error.URLError, KeyError, IndexError, json.JSONDecodeError, TimeoutError):
            return None

    def _call_openai(
        self, query: str, intent: str, retrieved_docs: list[dict], analytics: dict
    ) -> dict | None:
        url = "https://api.openai.com/v1/chat/completions"
        body = {
            "model": "gpt-4o-mini",
            "response_format": {"type": "json_object"},
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": "You are an Enterprise AI Operations Agent."},
                {"role": "user", "content": self._build_prompt(query, intent, retrieved_docs, analytics)},
            ],
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.config.openai_api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=12) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                text = data["choices"][0]["message"]["content"]
                return json.loads(text)
        except (urllib.error.URLError, KeyError, IndexError, json.JSONDecodeError, TimeoutError):
            return None

    @staticmethod
    def _deterministic_synthesis(
        query: str, intent: str, retrieved_docs: list[dict], analytics: dict
    ) -> dict:
        if not retrieved_docs:
            return {
                "provider": "local-deterministic",
                "estimated_severity": "P3",
                "summary": (
                    f"No direct historical match found for '{query}'. "
                    f"Current warehouse tracks {analytics.get('total_incidents', 0)} incidents "
                    f"(avg MTTR {analytics.get('avg_mttr_minutes', 0)} min)."
                ),
                "recommended_actions": [
                    "Collect service logs, recent deployment diffs, and resource telemetry.",
                    "Ingest new incident evidence via POST /api/etl/ingest to enrich the vector index.",
                ],
                "citations": [],
            }

        top = retrieved_docs[0]
        citations = [d["doc_id"] for d in retrieved_docs]
        actions = []
        for doc in retrieved_docs:
            for step in doc["resolution"].split(" | "):
                cleaned = step.strip()
                if cleaned and cleaned not in actions:
                    actions.append(cleaned)

        severity = top["severity"] if top["severity"] in {"P1", "P2", "P3", "P4"} else "P2"
        return {
            "provider": "local-deterministic",
            "estimated_severity": severity,
            "summary": (
                f"[{intent}] Top match {top['doc_id']} ({top['title']}, similarity={top['similarity']}) "
                f"in service '{top['service']}'. Warehouse average MTTR is {analytics.get('avg_mttr_minutes', 0)} min."
            ),
            "recommended_actions": actions[:5],
            "citations": citations,
        }
