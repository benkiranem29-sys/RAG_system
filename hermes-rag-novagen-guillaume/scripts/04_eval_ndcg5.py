from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from statistics import mean

from tqdm import tqdm

from hermes_rag.config import load_config
from hermes_rag.data_vidore import ViDoReDataset
from hermes_rag.embeddings_text import E5TextEmbedder, TextEmbedderConfig
from hermes_rag.eval_metrics import ndcg_at_k
from hermes_rag.qdrant_store import QdrantConfig, QdrantStore
from hermes_rag.retrieval_hybrid import hybrid_fuse
from hermes_rag.retrieval_text import TextRetrievalConfig, TextRetriever
from hermes_rag.retrieval_vdr import VDRIndexConfig, VDRRetriever
from hermes_rag.vdr_colpali import VDRColVisionEncoder, VDRConfig


def save_per_query_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "query_id",
                "query",
                "mode",
                "ndcg_at_5",
                "top_5",
                "n_relevant_docs",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def save_top_failures_csv(rows: list[dict], path: Path, top_n: int = 25) -> None:
    if not rows:
        return
    failures = sorted(rows, key=lambda x: x["ndcg_at_5"])[:top_n]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "query_id",
                "query",
                "mode",
                "ndcg_at_5",
                "top_5",
                "n_relevant_docs",
            ],
        )
        writer.writeheader()
        writer.writerows(failures)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--mode", choices=["text", "vdr", "hybrid"], required=True)
    parser.add_argument("--limit", type=int, default=200)
    args = parser.parse_args()

    cfg = load_config(args.config)
    ds = ViDoReDataset(split="test")
    qrels = ds.qrels_dict()
    qmap = ds.query_text_by_id()
    qids = list(qmap.keys())[: args.limit]

    store = QdrantStore(QdrantConfig(url=cfg.qdrant.url, api_key=cfg.qdrant.api_key))

    # Toujours nécessaire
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

    # IMPORTANT :
    # On ne charge le VDR QUE si le mode en a besoin.
    vdr = None
    if args.mode in {"vdr", "hybrid"}:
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

    per_query_rows: list[dict] = []
    scores: list[float] = []

    for qid in tqdm(qids, desc=f"Evaluating {args.mode}", unit="query"):
        query = qmap[qid]

        if args.mode == "text":
            ranking = [cid for cid, _, _ in text.search(query, k=5)]

        elif args.mode == "vdr":
            ranking = [cid for cid, _ in vdr.search(query, k=5)]

        else:  # hybrid
            fused = hybrid_fuse(
                [(cid, score) for cid, score, _ in text.search(query, k=10)],
                vdr.search(query, k=10),
                alpha=cfg.retrieval.alpha,
            )
            ranking = [cid for cid, _ in fused[:5]]

        score = ndcg_at_k(ranking, qrels.get(qid, {}), k=5)
        scores.append(score)

        per_query_rows.append(
            {
                "query_id": qid,
                "query": query,
                "mode": args.mode,
                "ndcg_at_5": round(score, 6),
                "top_5": json.dumps(ranking, ensure_ascii=False),
                "n_relevant_docs": len(qrels.get(qid, {})),
            }
        )

    avg_ndcg = mean(scores) if scores else 0.0
    timestamp = datetime.now().isoformat(timespec="seconds")

    output_dir = Path(cfg.paths.outputs_dir) / f"eval_{args.mode}"
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "timestamp": timestamp,
        "config_path": str(args.config),
        "mode": args.mode,
        "n_queries": len(scores),
        "ndcg_at_5": avg_ndcg,
        "alpha_used": cfg.retrieval.alpha if args.mode == "hybrid" else None,
    }

    summary_path = output_dir / "summary.json"
    per_query_path = output_dir / "per_query_scores.csv"
    failures_path = output_dir / "top_failures.csv"

    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    save_per_query_csv(per_query_rows, per_query_path)
    save_top_failures_csv(per_query_rows, failures_path, top_n=25)

    print("\n=== Evaluation terminée ===")
    print(f"Mode            : {args.mode}")
    print(f"Queries évaluées: {len(scores)}")
    print(f"nDCG@5          : {avg_ndcg:.6f}")
    if args.mode == "hybrid":
        print(f"Alpha utilisé   : {cfg.retrieval.alpha:.2f}")
    print(f"Résumé JSON     : {summary_path}")
    print(f"CSV par query   : {per_query_path}")
    print(f"Top failures    : {failures_path}")
    print("\nContenu summary.json :")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()