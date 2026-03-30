from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from datasets import load_dataset
from PIL import ImageDraw


def find_qrel_by_query_id(qrels, query_id: int):
    for row in qrels:
        if int(row["query_id"]) == query_id:
            return row
    raise ValueError(f"Aucun qrel trouvé pour query_id={query_id}")


def find_corpus_by_corpus_id(corpus, corpus_id: int):
    for row in corpus:
        if int(row["corpus_id"]) == corpus_id:
            return row
    raise ValueError(f"Aucune page trouvée pour corpus_id={corpus_id}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=int, default=None, help="Index dans le split qrels")
    parser.add_argument("--query-id", type=int, default=None, help="Query ID à visualiser")
    parser.add_argument("--output-dir", type=str, default="outputs/visualize_bboxes")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--max-boxes", type=int, default=None, help="Limiter le nombre de boxes affichées")
    args = parser.parse_args()

    if args.index is None and args.query_id is None:
        raise ValueError("Tu dois fournir --index ou --query-id")

    corpus = load_dataset("vidore/vidore_v3_pharmaceuticals", "corpus", split=args.split)
    qrels = load_dataset("vidore/vidore_v3_pharmaceuticals", "qrels", split=args.split)
    queries = load_dataset("vidore/vidore_v3_pharmaceuticals", "queries", split=args.split)

    if args.query_id is not None:
        item = find_qrel_by_query_id(qrels, args.query_id)
    else:
        if args.index < 0 or args.index >= len(qrels):
            raise IndexError(f"--index doit être entre 0 et {len(qrels) - 1}")
        item = qrels[args.index]

    query_id = int(item["query_id"])
    corpus_id = int(item["corpus_id"])
    score = int(item["score"])
    bounding_boxes = item.get("bounding_boxes", []) or []

    if args.max_boxes is not None:
        bounding_boxes = bounding_boxes[: args.max_boxes]

    query_text = None
    for q in queries:
        if int(q["query_id"]) == query_id:
            query_text = str(q["query"])
            break

    corpus_row = find_corpus_by_corpus_id(corpus, corpus_id)
    doc_id = str(corpus_row["doc_id"])
    page_number = int(corpus_row["page_number_in_doc"])
    image = corpus_row["image"].copy()

    draw = ImageDraw.Draw(image)

    for i, box in enumerate(bounding_boxes, start=1):
        if len(box) == 4:
            x1, y1, x2, y2 = box
            draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
            draw.text((x1 + 3, y1 + 3), str(i), fill="red")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    stem = f"query_{query_id}_corpus_{corpus_id}_doc_{doc_id}_page_{page_number}"
    image_path = output_dir / f"{stem}.png"
    meta_path = output_dir / f"{stem}.metadata.json"

    image.save(image_path)

    metadata = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "split": args.split,
        "query_id": query_id,
        "query_text": query_text,
        "corpus_id": corpus_id,
        "doc_id": doc_id,
        "page_number_in_doc": page_number,
        "score": score,
        "n_boxes": len(bounding_boxes),
        "bounding_boxes": bounding_boxes,
        "image_path": str(image_path),
    }

    meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== Visualisation bbox terminée ===")
    print(f"Query ID        : {query_id}")
    print(f"Corpus ID       : {corpus_id}")
    print(f"Doc ID          : {doc_id}")
    print(f"Page            : {page_number}")
    print(f"Score qrel      : {score}")
    print(f"Nombre de boxes : {len(bounding_boxes)}")
    print(f"Image sauvegardée : {image_path}")
    print(f"Métadonnées       : {meta_path}")
    if query_text:
        print(f"\nQuery:\n{query_text}")


if __name__ == "__main__":
    main()