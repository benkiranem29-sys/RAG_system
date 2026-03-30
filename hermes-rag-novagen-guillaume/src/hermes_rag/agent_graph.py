from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Literal, TypedDict
from uuid import uuid4

try:
    from langgraph.graph import END, StateGraph
except Exception:  # pragma: no cover
    END = "__end__"
    StateGraph = None

from .agent_tools import (
    RetrievalBundle,
    build_readable_answer,
    summarize_evidence,
    verify_claim,
)
from .audit_log import ImmutableAuditLogger
from .hermes_tools import draft_document, icsr_query, meddra_lookup


class AgentState(TypedDict, total=False):
    run_id: str
    query: str
    complexity: Literal["simple", "complex"]
    refined_query: str
    retrieved: List[dict]
    verification: Dict[str, Any]
    answer: str
    decision: str
    iterations: int


@dataclass
class AgentDependencies:
    retrieval: RetrievalBundle
    logger: ImmutableAuditLogger
    uncertainty_threshold: float = 0.45
    max_iterations: int = 4
    escalation_keywords: list[str] | None = None


def classify_query_complexity_factory(deps: AgentDependencies):
    escalation_keywords = [x.lower() for x in (deps.escalation_keywords or [])]

    def node(state: AgentState) -> AgentState:
        query = state["query"].lower()
        is_complex = any(k in query for k in escalation_keywords) or len(query.split()) > 14
        complexity = "complex" if is_complex else "simple"
        deps.logger.append_event(
            {
                "run_id": state["run_id"],
                "step": "classify_query_complexity",
                "query": state["query"],
                "complexity": complexity,
            }
        )
        return {**state, "complexity": complexity, "iterations": 0}

    return node


def retrieve_factory(deps: AgentDependencies):
    def node(state: AgentState) -> AgentState:
        query = state.get("refined_query") or state["query"]
        retrieved = deps.retrieval.hybrid_search(query, k=5)
        deps.logger.append_event(
            {
                "run_id": state["run_id"],
                "step": "retrieve",
                "query": query,
                "retrieved_ids": [x["corpus_id"] for x in retrieved],
            }
        )
        return {**state, "retrieved": retrieved}

    return node


def optional_refine_query_factory(deps: AgentDependencies):
    def node(state: AgentState) -> AgentState:
        if state["complexity"] == "simple":
            return state

        refined = state["query"] + " structured evidence risk factors severity"
        deps.logger.append_event(
            {
                "run_id": state["run_id"],
                "step": "optional_refine_query",
                "refined_query": refined,
            }
        )
        return {**state, "refined_query": refined}

    return node


def optional_second_retrieval_factory(deps: AgentDependencies):
    def node(state: AgentState) -> AgentState:
        if state["complexity"] == "simple":
            return state

        query = state.get("refined_query") or state["query"]
        second = deps.retrieval.hybrid_search(query, k=5)
        seen = {x["corpus_id"] for x in state.get("retrieved", [])}
        merged = state.get("retrieved", []) + [x for x in second if x["corpus_id"] not in seen]

        deps.logger.append_event(
            {
                "run_id": state["run_id"],
                "step": "optional_second_retrieval",
                "retrieved_ids": [x["corpus_id"] for x in merged],
            }
        )
        return {**state, "retrieved": merged}

    return node


def verify_claim_factory(deps: AgentDependencies):
    def node(state: AgentState) -> AgentState:
        verification = verify_claim(state["query"], state.get("retrieved", []))
        deps.logger.append_event(
            {
                "run_id": state["run_id"],
                "step": "verify_claim",
                "verification": verification,
            }
        )
        return {**state, "verification": verification}

    return node


def answer_or_escalate_factory(deps: AgentDependencies):
    def node(state: AgentState) -> AgentState:
        verification = state.get("verification", {"ok": False, "confidence": 0.0})
        retrieved = state.get("retrieved", [])
        confidence = verification.get("confidence", 0.0)

        if confidence < deps.uncertainty_threshold:
            answer = (
                "Réponse insuffisamment fiable. Escalade humaine recommandée.\n\n"
                f"Preuves:\n{summarize_evidence(retrieved)}"
            )
            decision = "escalate"

        elif state["complexity"] == "complex":
            query_l = state["query"].lower()
            liver = "hepatic" in query_l or "hépat" in query_l or "liver" in query_l

            if liver:
                terms = meddra_lookup("hepatic injury grade 3 grade 4 CTCAE")
                cases = icsr_query(
                    molecule="NVG-047",
                    meddra_codes=[x["code"] for x in terms["pts"]],
                    date_range="2022-03-01:2024-03-01",
                )
                draft = draft_document(
                    "EMA_rapid_safety_update_v2",
                    {"signal_type": "hepatic", **cases},
                )
                answer = (
                    build_readable_answer(state["query"], retrieved, confidence)
                    + "\n\nRésumé métier:\n"
                    + draft["content"]
                )
            else:
                answer = build_readable_answer(state["query"], retrieved, confidence)

            decision = "answer_with_review"

        else:
            answer = build_readable_answer(state["query"], retrieved, confidence)
            decision = "answer"

        deps.logger.append_event(
            {
                "run_id": state["run_id"],
                "step": "answer_or_escalate",
                "decision": decision,
            }
        )
        return {**state, "answer": answer, "decision": decision}

    return node


class SimpleCompiledAgent:
    def __init__(self, deps: AgentDependencies):
        self._classify = classify_query_complexity_factory(deps)
        self._retrieve = retrieve_factory(deps)
        self._refine = optional_refine_query_factory(deps)
        self._second = optional_second_retrieval_factory(deps)
        self._verify = verify_claim_factory(deps)
        self._answer = answer_or_escalate_factory(deps)

    def invoke(self, state: AgentState) -> AgentState:
        state = self._classify(state)
        state = self._retrieve(state)
        if state["complexity"] == "complex":
            state = self._refine(state)
            state = self._second(state)
        state = self._verify(state)
        state = self._answer(state)
        return state


def build_agent(deps: AgentDependencies):
    if StateGraph is None:
        return SimpleCompiledAgent(deps)

    graph = StateGraph(AgentState)
    graph.add_node("classify_query_complexity", classify_query_complexity_factory(deps))
    graph.add_node("retrieve", retrieve_factory(deps))
    graph.add_node("optional_refine_query", optional_refine_query_factory(deps))
    graph.add_node("optional_second_retrieval", optional_second_retrieval_factory(deps))
    graph.add_node("verify_claim", verify_claim_factory(deps))
    graph.add_node("answer_or_escalate", answer_or_escalate_factory(deps))

    graph.set_entry_point("classify_query_complexity")
    graph.add_edge("classify_query_complexity", "retrieve")
    graph.add_conditional_edges(
        "retrieve",
        lambda state: "verify_claim" if state["complexity"] == "simple" else "optional_refine_query",
        {
            "verify_claim": "verify_claim",
            "optional_refine_query": "optional_refine_query",
        },
    )
    graph.add_edge("optional_refine_query", "optional_second_retrieval")
    graph.add_edge("optional_second_retrieval", "verify_claim")
    graph.add_edge("verify_claim", "answer_or_escalate")
    graph.add_edge("answer_or_escalate", END)
    return graph.compile()


def run_agent(agent, query: str) -> AgentState:
    run_id = str(uuid4())
    return agent.invoke({"run_id": run_id, "query": query})