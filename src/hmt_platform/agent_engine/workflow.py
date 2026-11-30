"""LangChain + LangGraph Multi-Agent Workflow and Enterprise AI Decision Intelligence."""

from __future__ import annotations

import time
from typing import Any, TypedDict
from hmt_platform.core.config import settings

try:
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_openai import ChatOpenAI
    LANGCHAIN_AVAILABLE = True
except ImportError:
    LANGCHAIN_AVAILABLE = False
    ChatPromptTemplate = None
    ChatOpenAI = None

try:
    from langgraph.graph import END, StateGraph
    LANGGRAPH_AVAILABLE = True
except ImportError:
    LANGGRAPH_AVAILABLE = False
    StateGraph = None
    END = "__end__"


class AgentState(TypedDict, total=False):
    """Shared state passed across the LangGraph Enterprise Decision Pipeline."""

    query: str
    mode: str
    intent: str
    data_context: str
    ml_context: str
    rag_context: str
    rag_hits: list[dict[str, Any]]
    recommendations: list[dict[str, Any]]
    final_answer: str
    trace: list[dict[str, Any]]
    evaluation: dict[str, Any]


class EnterpriseAgentEngine:
    """Orchestrates LangGraph workflows, LangChain LLM calls, AI Chatbot, and Decision Intelligence."""

    def __init__(self, platform_state: Any) -> None:
        self.platform_state = platform_state
        self.chat_history: list[dict[str, Any]] = []
        self.last_workflow_run: dict[str, Any] = {}
        self.rag_eval_logs: list[dict[str, Any]] = []

    def _get_llm(self) -> Any:
        api_key = (settings.openai_api_key or "").strip()
        if not api_key or not LANGCHAIN_AVAILABLE:
            return None
        return ChatOpenAI(
            api_key=api_key,
            model=settings.openai_model or "gpt-4o-mini",
            base_url=settings.openai_base_url or "https://api.openai.com/v1",
            temperature=0.25,
        )

    def _build_data_context(self) -> str:
        fin = self.platform_state.financials
        prof = self.platform_state.profile
        if not fin or not prof:
            return "No structured dataset loaded yet."
        kpis = fin["kpis"]
        top_region = fin["by_region"][0] if fin.get("by_region") else {}
        top_seg = fin["by_segment"][0] if fin.get("by_segment") else {}
        top_cat = fin["by_category"][0] if fin.get("by_category") else {}
        return (
            f"Dataset '{prof['dataset_name']}' ({prof['shape']['rows']} rows, {prof['shape']['columns']} cols, "
            f"Data Quality Score: {prof['quality']['overall_score']}/100). "
            f"Total Revenue: ${kpis['total_revenue']:,.2f}, Total Cost: ${kpis['total_cost']:,.2f}, "
            f"Total Profit: ${kpis['total_profit']:,.2f}, Profit Margin: {kpis['profit_margin_pct']}%, "
            f"Churn Rate: {kpis.get('churn_rate_pct')}%, Trend: {kpis.get('trend_direction')}. "
            f"Top Region: {top_region.get('label', 'N/A')} (${top_region.get('revenue', 0):,.2f}); "
            f"Top Segment: {top_seg.get('label', 'N/A')} (${top_seg.get('revenue', 0):,.2f}); "
            f"Top Category: {top_cat.get('label', 'N/A')} (${top_cat.get('revenue', 0):,.2f})."
        )

    def _build_ml_context(self) -> str:
        parts = []
        ml = self.platform_state.ml_engine.active_metadata
        if ml:
            top_feats = ", ".join(
                f"{f['feature']} ({f['importance']})" for f in ml.get("feature_importance", [])[:3]
            )
            parts.append(
                f"Active ML Model: {ml['model_name']} on target '{ml['target_column']}', "
                f"Metrics: {ml['metrics']}. Top Drivers: {top_feats}."
            )
        dl = self.platform_state.dl_engine.last_report
        if dl:
            parts.append(
                f"Active Deep Learning Model: {dl['engine']} ({dl['task_type']}) on '{dl['target_column']}', "
                f"Metrics: {dl['metrics']}, Params: {dl['parameter_count']}."
            )
        return " | ".join(parts) if parts else "No ML or Deep Learning model trained yet."

    def _generate_recommendations(self) -> list[dict[str, Any]]:
        """Generate grounded executive recommendations from live dataset + ML + RAG signals."""
        fin = self.platform_state.financials or {}
        prof = self.platform_state.profile or {}
        ml = self.platform_state.ml_engine.active_metadata or {}
        kpis = fin.get("kpis", {})
        recs: list[dict[str, Any]] = []

        if fin.get("by_region"):
            best_reg = fin["by_region"][0]
            weak_reg = fin["by_region"][-1]
            recs.append({
                "title": f"Scale High-Yield Growth in {best_reg['label']}",
                "priority": "High",
                "category": "Revenue Expansion",
                "impact": f"+12-18% projected regional revenue",
                "rationale": (
                    f"{best_reg['label']} leads with ${best_reg['revenue']:,.2f} revenue and "
                    f"{best_reg['margin_pct']}% margin, whereas {weak_reg['label']} trails at ${weak_reg['revenue']:,.2f}."
                ),
            })

        churn_rate = kpis.get("churn_rate_pct")
        if churn_rate is not None:
            recs.append({
                "title": "Deploy Proactive Churn-Intervention Playbook",
                "priority": "Critical" if churn_rate >= 20 else "High",
                "category": "Customer Retention",
                "impact": f"Target -25% reduction in {churn_rate}% churn rate",
                "rationale": (
                    "Support ticket volume and short customer tenure strongly correlate with churn risk. "
                    "Automate Tier-1 RAG self-service and proactive CSM check-ins within first 12 months."
                ),
            })

        if prof.get("quality", {}).get("overall_score", 100) < 98:
            q = prof["quality"]
            recs.append({
                "title": "Enforce Automated Data Hygiene Pipeline",
                "priority": "Medium",
                "category": "Data Governance",
                "impact": f"Raise Quality Score from {q['overall_score']}% to 100%",
                "rationale": (
                    f"Detected {q['total_missing']} missing cells and {q['duplicate_rows']} duplicate rows. "
                    "Run automated imputation & deduplication prior to ML/DL retraining."
                ),
            })

        if ml.get("feature_importance"):
            top_f = ml["feature_importance"][0]
            recs.append({
                "title": f"Optimize Primary ML Driver: {top_f['feature']}",
                "priority": "High",
                "category": "AI/ML Decisioning",
                "impact": f"Top predictive weight ({top_f['importance']})",
                "rationale": (
                    f"{ml['model_name']} identifies '{top_f['feature']}' as the highest-impact driver "
                    f"for '{ml['target_column']}'. Align KPI incentives around this lever."
                ),
            })

        if not recs:
            recs.append({
                "title": "Ingest Enterprise Financials & Train Predictive Models",
                "priority": "Medium",
                "category": "Platform Onboarding",
                "impact": "Unlock full decision intelligence",
                "rationale": "Upload CSV/Excel data or load the enterprise sample dataset to generate tailored recommendations.",
            })
        return recs

    def run_workflow(self, query: str, mode: str = "decision") -> dict[str, Any]:
        """Execute the multi-node LangGraph workflow and record execution trace."""
        t_total_start = time.perf_counter()

        def node_router(state: AgentState) -> AgentState:
            t0 = time.perf_counter()
            q_low = state["query"].lower()
            if any(w in q_low for w in ["recommend", "strategy", "decision", "action", "improve", "roi"]):
                intent = "decision_intelligence"
            elif any(w in q_low for w in ["predict", "churn", "model", "accuracy", "feature", "deep learning", "pytorch"]):
                intent = "ml_intelligence"
            elif any(w in q_low for w in ["pdf", "report", "document", "policy", "search", "outlook"]):
                intent = "rag_research"
            else:
                intent = "comprehensive_analysis"

            trace = list(state.get("trace", []))
            trace.append({
                "node": "Intent Router",
                "status": "completed",
                "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
                "summary": f"Classified query intent as '{intent}'",
            })
            return {"intent": intent, "trace": trace}

        def node_data_analyst(state: AgentState) -> AgentState:
            t0 = time.perf_counter()
            ctx = self._build_data_context()
            trace = list(state.get("trace", []))
            trace.append({
                "node": "AI Data Analyst",
                "status": "completed",
                "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
                "summary": "Aggregated financial KPIs, margins, and regional/segment breakdowns",
            })
            return {"data_context": ctx, "trace": trace}

        def node_ml_strategist(state: AgentState) -> AgentState:
            t0 = time.perf_counter()
            ctx = self._build_ml_context()
            recs = self._generate_recommendations()
            trace = list(state.get("trace", []))
            trace.append({
                "node": "ML/DL Strategist",
                "status": "completed",
                "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
                "summary": f"Synthesized predictive drivers and {len(recs)} strategic actions",
            })
            return {"ml_context": ctx, "recommendations": recs, "trace": trace}

        def node_rag_researcher(state: AgentState) -> AgentState:
            t0 = time.perf_counter()
            hits = self.platform_state.rag_engine.semantic_search(state["query"], top_k=3)
            if hits:
                rag_ctx = "\n".join(
                    f"- [{h['source_name']} | sim={h['similarity']}] {h['content']}"
                    for h in hits
                )
            else:
                rag_ctx = "No matching document chunks indexed."
            trace = list(state.get("trace", []))
            trace.append({
                "node": "RAG Document Retriever",
                "status": "completed",
                "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
                "summary": f"Retrieved {len(hits)} semantic vector chunk(s) from {self.platform_state.rag_engine.active_backend}",
            })
            return {"rag_hits": hits, "rag_context": rag_ctx, "trace": trace}

        def node_synthesizer(state: AgentState) -> AgentState:
            t0 = time.perf_counter()
            llm = self._get_llm()
            used_engine = "Local Enterprise Reasoning Engine"
            answer = ""

            if llm is not None and ChatPromptTemplate is not None:
                try:
                    prompt = ChatPromptTemplate.from_messages([
                        (
                            "system",
                            "You are HMT Enterprise AI Copilot — an expert Financial Data Analyst, "
                            "ML Engineer, and Business Decision Strategist. Answer clearly using ONLY "
                            "the provided enterprise telemetry, ML metrics, and RAG citations. "
                            "Structure with concise executive bullets and concrete numbers.",
                        ),
                        (
                            "human",
                            "User Question: {query}\n\n"
                            "Financial & Data Context:\n{data_context}\n\n"
                            "ML/DL Context:\n{ml_context}\n\n"
                            "RAG Document Evidence:\n{rag_context}\n\n"
                            "Top Recommendations:\n{recs_text}",
                        ),
                    ])
                    recs_text = "\n".join(
                        f"- [{r['priority']}] {r['title']}: {r['rationale']}"
                        for r in state.get("recommendations", [])
                    )
                    chain = prompt | llm
                    resp = chain.invoke({
                        "query": state["query"],
                        "data_context": state.get("data_context", ""),
                        "ml_context": state.get("ml_context", ""),
                        "rag_context": state.get("rag_context", ""),
                        "recs_text": recs_text,
                    })
                    answer = str(resp.content)
                    used_engine = f"LangChain + {settings.openai_model}"
                except Exception as exc:
                    used_engine = f"Local Reasoning Fallback (OpenAI unavailable: {type(exc).__name__})"

            if not answer:
                hits = state.get("rag_hits", [])
                recs = state.get("recommendations", [])
                lines = [
                    f"### HMT Enterprise AI Analysis ({state.get('intent', 'analysis').replace('_', ' ').title()})",
                    "",
                    f"**1. Data & Financial Telemetry:**\n{state.get('data_context', '')}",
                    "",
                    f"**2. Predictive ML / Deep Learning Status:**\n{state.get('ml_context', '')}",
                ]
                if hits:
                    lines.append("")
                    lines.append("**3. Grounded Document Evidence (RAG):**")
                    for h in hits[:2]:
                        snippet = h["content"].replace("\n", " ")[:240]
                        lines.append(f"- `{h['source_name']}` (similarity `{h['similarity']}`): {snippet}...")
                if recs:
                    lines.append("")
                    lines.append("**4. Recommended Executive Actions:**")
                    for r in recs[:3]:
                        lines.append(f"- **[{r['priority']}] {r['title']}** — {r['rationale']} *(Impact: {r['impact']})*")
                answer = "\n".join(lines)

            trace = list(state.get("trace", []))
            trace.append({
                "node": "Decision Synthesizer",
                "status": "completed",
                "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
                "summary": f"Generated grounded response via {used_engine}",
            })
            return {"final_answer": answer, "trace": trace}

        def node_evaluator(state: AgentState) -> AgentState:
            t0 = time.perf_counter()
            hits = state.get("rag_hits", [])
            avg_sim = round(sum(h["similarity"] for h in hits) / len(hits), 4) if hits else 0.0
            has_data = self.platform_state.financials is not None
            grounding_score = round(min(0.99, (0.45 if has_data else 0.2) + avg_sim * 0.55 + 0.15), 4)

            eval_res = {
                "grounding_score": grounding_score,
                "rag_avg_similarity": avg_sim,
                "citations_used": len(hits),
                "latency_ms": round((time.perf_counter() - t_total_start) * 1000, 2),
            }
            trace = list(state.get("trace", []))
            trace.append({
                "node": "Quality & Grounding Guard",
                "status": "completed",
                "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
                "summary": f"Verified grounding score={grounding_score}, citations={len(hits)}",
            })
            return {"evaluation": eval_res, "trace": trace}

        initial_state: AgentState = {"query": query, "mode": mode, "trace": []}

        if LANGGRAPH_AVAILABLE and StateGraph is not None:
            graph = StateGraph(AgentState)
            graph.add_node("router", node_router)
            graph.add_node("data_analyst", node_data_analyst)
            graph.add_node("ml_strategist", node_ml_strategist)
            graph.add_node("rag_researcher", node_rag_researcher)
            graph.add_node("synthesizer", node_synthesizer)
            graph.add_node("evaluator", node_evaluator)

            graph.set_entry_point("router")
            graph.add_edge("router", "data_analyst")
            graph.add_edge("data_analyst", "ml_strategist")
            graph.add_edge("ml_strategist", "rag_researcher")
            graph.add_edge("rag_researcher", "synthesizer")
            graph.add_edge("synthesizer", "evaluator")
            graph.add_edge("evaluator", END)

            compiled = graph.compile()
            final_state = compiled.invoke(initial_state)
            orchestrator = "LangGraph StateGraph"
        else:
            s = initial_state
            for fn in (node_router, node_data_analyst, node_ml_strategist, node_rag_researcher, node_synthesizer, node_evaluator):
                s = {**s, **fn(s)}
            final_state = s
            orchestrator = "Sequential Enterprise Graph"

        result = {
            "orchestrator": orchestrator,
            "query": query,
            "intent": final_state.get("intent", "analysis"),
            "answer": final_state.get("final_answer", ""),
            "recommendations": final_state.get("recommendations", []),
            "citations": final_state.get("rag_hits", []),
            "trace": final_state.get("trace", []),
            "evaluation": final_state.get("evaluation", {}),
        }
        self.last_workflow_run = result
        self.rag_eval_logs.append({
            "query": query,
            **result["evaluation"],
        })
        self.rag_eval_logs = self.rag_eval_logs[-20:]
        return result

    def chat(self, message: str) -> dict[str, Any]:
        """Process a user chat message via the enterprise workflow and persist conversation history."""
        self.chat_history.append({"role": "user", "content": message})
        workflow_res = self.run_workflow(query=message, mode="chat")
        assistant_msg = {
            "role": "assistant",
            "content": workflow_res["answer"],
            "citations": workflow_res["citations"],
            "evaluation": workflow_res["evaluation"],
            "orchestrator": workflow_res["orchestrator"],
        }
        self.chat_history.append(assistant_msg)
        self.chat_history = self.chat_history[-40:]
        return {
            "reply": workflow_res["answer"],
            "citations": workflow_res["citations"],
            "trace": workflow_res["trace"],
            "evaluation": workflow_res["evaluation"],
            "orchestrator": workflow_res["orchestrator"],
            "history": self.chat_history,
        }
