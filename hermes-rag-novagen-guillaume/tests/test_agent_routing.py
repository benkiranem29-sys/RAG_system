from hermes_rag.agent_graph import AgentDependencies, build_agent, run_agent
from hermes_rag.agent_tools import RetrievalBundle
from hermes_rag.audit_log import AuditLogConfig, ImmutableAuditLogger


class DummyText:
    def search(self, query, k=5):
        return [(1, 0.9, {"doc_id": "doc", "page_number_in_doc": 1})]


class DummyVDR:
    def search(self, query, k=5):
        return [(1, 0.8)]


def test_agent_routes_simple(tmp_path):
    retrieval = RetrievalBundle(text_retriever=DummyText(), vdr_retriever=DummyVDR(), alpha=0.6)
    logger = ImmutableAuditLogger(AuditLogConfig(path=str(tmp_path / "events.jsonl"), hash_path=str(tmp_path / "hash.txt")))
    deps = AgentDependencies(retrieval=retrieval, logger=logger, escalation_keywords=["signal"])
    agent = build_agent(deps)
    state = run_agent(agent, "Quel est le temps moyen au diagnostic ?")
    assert state["complexity"] == "simple"
