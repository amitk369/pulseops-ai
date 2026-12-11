"""Agentic AI Orchestrator: Plan -> Tool Execution -> Synthesize -> Verify Guardrails."""

import time
import uuid

from src.config import AppConfig
from src.data_pipeline import DataWarehouse
from src.llm_client import LlmClient
from src.ml_retriever import TfIdfVectorIndex


class EnterpriseOpsAgent:
    """Multi-step ReAct-style agent with tool registry, guardrails, and trace audit."""

    def __init__(
        self,
        config: AppConfig,
        warehouse: DataWarehouse,
        retriever: TfIdfVectorIndex,
        llm_client: LlmClient,
    ) -> None:
        self.config = config
        self.warehouse = warehouse
        self.retriever = retriever
        self.llm_client = llm_client
        self.tools = {
            "search_knowledge_base": self._tool_search_kb,
            "query_warehouse_metrics": self._tool_warehouse_metrics,
            "evaluate_sla_policy": self._tool_sla_policy,
        }

    @staticmethod
    def _classify_intent(query: str) -> str:
        q = query.lower()
        if any(k in q for k in ("sla", "mttr", "metric", "count", "summary", "how many")):
            return "analytics_and_sla"
        if any(k in q for k in ("oom", "pod", "kubernetes", "latency", "401", "lag", "error", "outage", "spike")):
            return "incident_triage"
        return "knowledge_lookup"

    def _tool_search_kb(self, args: dict) -> dict:
        query = str(args.get("query", "")).strip()
        top_k = int(args.get("top_k", self.config.top_k_retrieval))
        hits = self.retriever.search(query, top_k=top_k)
        return {"hit_count": len(hits), "hits": hits}

    def _tool_warehouse_metrics(self, _args: dict) -> dict:
        return self.warehouse.get_analytics_summary()

    @staticmethod
    def _tool_sla_policy(args: dict) -> dict:
        severity = str(args.get("severity", "P2")).upper()
        sla_minutes = {"P1": 30, "P2": 120, "P3": 480, "P4": 1440}.get(severity, 120)
        avg_mttr = float(args.get("avg_mttr_minutes", 0.0))
        at_risk = avg_mttr > sla_minutes
        return {
            "severity": severity,
            "sla_target_minutes": sla_minutes,
            "warehouse_avg_mttr": avg_mttr,
            "sla_breach_risk": at_risk,
        }

    def run(self, query: str) -> dict:
        """Execute bounded multi-step agent loop and persist audit trace."""
        clean_query = " ".join(query.strip().split())
        if not clean_query:
            raise ValueError("Query must not be empty")

        start = time.perf_counter()
        run_id = f"run-{uuid.uuid4().hex[:10]}"
        trace: list[dict] = []

        # Step 1: Plan
        intent = self._classify_intent(clean_query)
        plan = ["search_knowledge_base", "query_warehouse_metrics", "evaluate_sla_policy"]
        trace.append(
            {
                "step": 1,
                "phase": "PLAN",
                "detail": f"Classified intent='{intent}', planned tools={plan}",
            }
        )

        # Step 2..N: Bounded Tool Execution (respecting max_agent_steps guardrail)
        tool_outputs: dict[str, dict] = {}
        step_num = 2

        for tool_name in plan:
            if step_num > self.config.max_agent_steps:
                trace.append(
                    {
                        "step": step_num,
                        "phase": "GUARDRAIL_STOP",
                        "detail": f"Reached max_agent_steps={self.config.max_agent_steps}",
                    }
                )
                break

            t0 = time.perf_counter()
            if tool_name == "search_knowledge_base":
                args = {"query": clean_query, "top_k": self.config.top_k_retrieval}
            elif tool_name == "query_warehouse_metrics":
                args = {}
            else:
                hits = tool_outputs.get("search_knowledge_base", {}).get("hits", [])
                top_sev = hits[0]["severity"] if hits else "P2"
                avg_mttr = tool_outputs.get("query_warehouse_metrics", {}).get("avg_mttr_minutes", 0.0)
                args = {"severity": top_sev, "avg_mttr_minutes": avg_mttr}

            result = self.tools[tool_name](args)
            tool_outputs[tool_name] = result
            elapsed = round((time.perf_counter() - t0) * 1000, 2)
            trace.append(
                {
                    "step": step_num,
                    "phase": "TOOL_CALL",
                    "tool": tool_name,
                    "args": args,
                    "duration_ms": elapsed,
                    "observation_summary": self._summarize_observation(tool_name, result),
                }
            )
            step_num += 1

        # Synthesis step
        hits = tool_outputs.get("search_knowledge_base", {}).get("hits", [])
        analytics = tool_outputs.get("query_warehouse_metrics", {})
        sla = tool_outputs.get("evaluate_sla_policy", {})
        synthesis = self.llm_client.synthesize_triage(clean_query, intent, hits, analytics)

        # Verification / Groundedness Guardrail
        valid_ids = {h["doc_id"] for h in hits}
        cited = [c for c in synthesis.get("citations", []) if c in valid_ids]
        guardrail_passed = set(synthesis.get("citations", [])).issubset(valid_ids)
        synthesis["citations"] = cited

        top_sim = hits[0]["similarity"] if hits else 0.0
        confidence = round(min(0.98, 0.35 + 0.60 * top_sim), 2) if hits else 0.25

        trace.append(
            {
                "step": step_num,
                "phase": "VERIFY_GUARDRAIL",
                "detail": (
                    f"Grounded citations verified ({len(cited)} valid); "
                    f"provider={synthesis.get('provider')}; sla_risk={sla.get('sla_breach_risk')}"
                ),
                "guardrail_passed": guardrail_passed,
            }
        )

        total_ms = round((time.perf_counter() - start) * 1000, 2)
        response = {
            "run_id": run_id,
            "query": clean_query,
            "intent": intent,
            "confidence": confidence,
            "guardrail_passed": guardrail_passed,
            "latency_ms": total_ms,
            "sla_assessment": sla,
            "retrieved_evidence": hits,
            "synthesis": synthesis,
            "trace": trace,
        }

        self.warehouse.save_agent_run(
            run_id=run_id,
            query=clean_query,
            intent=intent,
            confidence=confidence,
            guardrail_passed=guardrail_passed,
            latency_ms=total_ms,
            response=synthesis,
            trace=trace,
        )
        return response

    @staticmethod
    def _summarize_observation(tool_name: str, result: dict) -> str:
        if tool_name == "search_knowledge_base":
            return f"Retrieved {result.get('hit_count', 0)} relevant docs via TF-IDF cosine search."
        if tool_name == "query_warehouse_metrics":
            return (
                f"Warehouse has {result.get('total_incidents', 0)} incidents, "
                f"avg MTTR {result.get('avg_mttr_minutes', 0)}m, P1={result.get('p1_count', 0)}."
            )
        return (
            f"SLA target={result.get('sla_target_minutes')}m for {result.get('severity')}, "
            f"breach_risk={result.get('sla_breach_risk')}."
        )
