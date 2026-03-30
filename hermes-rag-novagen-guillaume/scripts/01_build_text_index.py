from __future__ import annotations

import argparse

from hermes_rag.config import load_config
from hermes_rag.data_vidore import ViDoReDataset
from hermes_rag.embeddings_text import E5TextEmbedder, TextEmbedderConfig
from hermes_rag.qdrant_store import QdrantConfig, QdrantStore
from hermes_rag.retrieval_text import TextRetrievalConfig, TextRetriever


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)

    ds = ViDoReDataset(split="test")
    pages = ds.corpus_pages()
    payloads = ds.corpus_payloads()

    embedder = E5TextEmbedder(
        TextEmbedderConfig(
            model_name=cfg.text.model_name,
            max_length=cfg.text.max_length,
            device=cfg.text.device,
            batch_size=getattr(cfg.text, "batch_size", 8),
        )
    )

    store = QdrantStore(
        QdrantConfig(
            url=cfg.qdrant.url,
            api_key=cfg.qdrant.api_key,
            timeout=300,
        )
    )

    retriever = TextRetriever(
        store,
        embedder,
        TextRetrievalConfig(
            collection=cfg.qdrant.text_collection,
            dim=768,
            upsert_batch_size=64,
        ),
    )

    retriever.index_pages(
        [p.corpus_id for p in pages],
        [p.markdown for p in pages],
        payloads,
    )

    print(f"indexed text collection={cfg.qdrant.text_collection} pages={len(pages)}")


if __name__ == "__main__":
    main()