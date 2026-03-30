from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from hermes_rag.agent_graph import AgentDependencies, build_agent, run_agent
from hermes_rag.agent_tools import RetrievalBundle
from hermes_rag.audit_log import AuditLogConfig, ImmutableAuditLogger
from hermes_rag.config import load_config
from hermes_rag.embeddings_text import E5TextEmbedder, TextEmbedderConfig
from hermes_rag.qdrant_store import QdrantConfig, QdrantStore
from hermes_rag.retrieval_text import TextRetrievalConfig, TextRetriever
from hermes_rag.retrieval_vdr import VDRIndexConfig, VDRRetriever
from hermes_rag.vdr_colpali import VDRColVisionEncoder, VDRConfig


def make_json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): make_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [make_json_safe(x) for x in obj]
    if isinstance(obj, tuple):
        return [make_json_safe(x) for x in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--query", required=True)
    parser.add_argument("--mock-vdr", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.mock_vdr:
        cfg.vdr.mock = True

    store = QdrantStore(QdrantConfig(url=cfg.qdrant.url, api_key=cfg.qdrant.api_key))

    text = TextRetriever(
        store,
        E5TextEmbedder(
            TextEmbedderConfig(
                model_name=cfg.text.model_name,
                max_length=cfg.text.max_length,
                device=cfg.text.device,
            )
        ),
        TextRetrievalConfig(collection=cfg.qdrant.text_collection),
    )

    vdr = VDRRetriever(
        store,
        VDRColVisionEncoder(
            VDRConfig(
                backend=cfg.vdr.backend,
                model_name=cfg.vdr.model_name,
                device_map=cfg.vdr.device_map,
                torch_dtype=cfg.vdr.torch_dtype,
                mock=cfg.vdr.mock,
            )
        ),
        VDRIndexConfig(collection=cfg.qdrant.vdr_collection),
    )

    retrieval = RetrievalBundle(
        text_retriever=text,
        vdr_retriever=vdr,
        alpha=cfg.retrieval.alpha,
    )

    logger = ImmutableAuditLogger(
        AuditLogConfig(
            path=cfg.logging.audit_path,
            hash_path=cfg.logging.hash_path,
        )
    )

    deps = AgentDependencies(
        retrieval=retrieval,
        logger=logger,
        uncertainty_threshold=cfg.agent.uncertainty_threshold,
        max_iterations=cfg.agent.max_iterations,
        escalation_keywords=cfg.agent.escalation_keywords,
    )

    agent = build_agent(deps)
    result = run_agent(agent, args.query)

    decision = result.get("decision")
    answer = result.get("answer")

    print("=== DECISION ===")
    print(decision)
    print("=== ANSWER ===")
    print(answer)

    output_dir = Path("outputs/test_agent")
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = output_dir / f"agent_run_{timestamp}.json"
    txt_path = output_dir / f"agent_run_{timestamp}.txt"

    output_payload = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "config_path": args.config,
        "query": args.query,
        "mock_vdr": args.mock_vdr,
        "decision": decision,
        "answer": answer,
        "final_state": make_json_safe(result),
    }

    json_path.write_text(
        json.dumps(output_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    txt_content = (
        f"Timestamp: {output_payload['timestamp']}\n"
        f"Config: {output_payload['config_path']}\n"
        f"Query: {output_payload['query']}\n"
        f"Mock VDR: {output_payload['mock_vdr']}\n\n"
        f"DECISION:\n{decision}\n\n"
        f"ANSWER:\n{answer}\n"
    )
    txt_path.write_text(txt_content, encoding="utf-8")

    print(f"\nSaved JSON to: {json_path}")
    print(f"Saved TXT  to: {txt_path}")


if __name__ == "__main__":
    main()