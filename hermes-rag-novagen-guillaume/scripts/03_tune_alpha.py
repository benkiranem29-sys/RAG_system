from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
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


def save_curve_csv(curve: list[tuple[float, float]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["alpha", "ndcg_at_5"])
        for alpha, score in curve:
            writer.writerow([alpha, score])


def save_curve_plot(
    curve: list[tuple[float, float]],
    path: Path,
    best_alpha: float,
    best_ndcg5: float,
) -> None:
    xs = [x for x, _ in curve]
    ys = [y for _, y in curve]

    plt.figure(figsize=(8, 5))
    plt.plot(xs, ys, marker="o")
    plt.axvline(best_alpha, linestyle="--")
    plt.xlabel("alpha")
    plt.ylabel("nDCG@5")
    plt.title("Alpha tuning - Hybrid retrieval")
    plt.annotate(
        f"best_alpha={best_alpha:.2f}\nbest_nDCG@5={best_ndcg5:.4f}",
        xy=(best_alpha, best_ndcg5),
        xytext=(best_alpha, best_ndcg5),
    )
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def tune_alpha_with_progress(
    qids: list[int],
    qrels: dict[int, dict[int, int]],
    qmap: dict[int, str],
    text: TextRetriever,
    vdr: VDRRetriever,
    alphas: list[float] | None = None,
    k: int = 5,
) -> dict:
    if alphas is None:
        alphas = [round(x * 0.05, 2) for x in range(21)]  # 0.00 -> 1.00

    curve: list[tuple[float, float]] = []

    for alpha in tqdm(alphas, desc="Tuning alpha", position=0):
        scores: list[float] = []

        for qid in tqdm(qids, desc=f"Queries alpha={alpha:.2f}", position=1, leave=False):
            query = qmap[qid]

            text_results = [(cid, score) for cid, score, _ in text.search(query, k=10)]
            vdr_results = vdr.search(query, k=10)

            fused = hybrid_fuse(text_results, vdr_results, alpha=alpha)
            ranking = [cid for cid, _ in fused[:k]]

            score = ndcg_at_k(ranking, qrels.get(qid, {}), k=k)
            scores.append(score)

        avg_score = sum(scores) / len(scores) if scores else 0.0
        curve.append((alpha, avg_score))

    best_alpha, best_ndcg5 = max(curve, key=lambda x: x[1])

    return {
        "best_alpha": best_alpha,
        "best_ndcg5": best_ndcg5,
        "curve": curve,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--limit", type=int, default=200, help="Nombre de queries utilisées pour le tuning")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ds = ViDoReDataset(split="test")
    qrels = ds.qrels_dict()
    qmap = ds.query_text_by_id()
    qids = list(qmap.keys())[: args.limit]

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

    result = tune_alpha_with_progress(
        qids=qids,
        qrels=qrels,
        qmap=qmap,
        text=text,
        vdr=vdr,
        k=5,
    )

    outputs_dir = Path(cfg.paths.outputs_dir)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().isoformat(timespec="seconds")

    json_payload = {
        "timestamp": timestamp,
        "config_path": str(args.config),
        "n_queries": len(qids),
        "best_alpha": result["best_alpha"],
        "best_ndcg5": result["best_ndcg5"],
        "curve": [
            {"alpha": alpha, "ndcg_at_5": score}
            for alpha, score in result["curve"]
        ],
    }

    json_path = outputs_dir / "alpha_tuning.json"
    csv_path = outputs_dir / "alpha_tuning_curve.csv"
    png_path = outputs_dir / "alpha_tuning_curve.png"

    json_path.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")
    save_curve_csv(result["curve"], csv_path)
    save_curve_plot(
        result["curve"],
        png_path,
        result["best_alpha"],
        result["best_ndcg5"],
    )

    print("\n=== Alpha tuning terminé ===")
    print(f"Queries utilisées : {len(qids)}")
    print(f"Meilleur alpha   : {result['best_alpha']:.2f}")
    print(f"Meilleur nDCG@5  : {result['best_ndcg5']:.4f}")
    print(f"JSON sauvegardé  : {json_path}")
    print(f"CSV sauvegardé   : {csv_path}")
    print(f"Plot sauvegardé  : {png_path}")
    print("\nContenu JSON :")
    print(json.dumps(json_payload, indent=2))


if __name__ == "__main__":
    main()