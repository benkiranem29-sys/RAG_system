from __future__ import annotations

import argparse

from hermes_rag.config import load_config
from hermes_rag.data_vidore import ViDoReDataset
from hermes_rag.qdrant_store import QdrantConfig, QdrantStore
from hermes_rag.retrieval_vdr import VDRIndexConfig, VDRRetriever
from hermes_rag.vdr_colpali import VDRColVisionEncoder, VDRConfig


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)

    ds = ViDoReDataset(split="test")
    pages = ds.corpus_pages()
    payloads = ds.corpus_payloads()
    images = [p.image for p in pages]

    encoder = VDRColVisionEncoder(VDRConfig(
        backend=cfg.vdr.backend,
        model_name=cfg.vdr.model_name,
        device_map=cfg.vdr.device_map,
        torch_dtype=cfg.vdr.torch_dtype,
        mock=cfg.vdr.mock,
    ))
    store = QdrantStore(QdrantConfig(url=cfg.qdrant.url, api_key=cfg.qdrant.api_key))
    retriever = VDRRetriever(store, encoder, VDRIndexConfig(collection=cfg.qdrant.vdr_collection))
    retriever.index_pages(
        [p.corpus_id for p in pages],
        images,
        payloads,
        batch_size=getattr(cfg.vdr, "batch_size", 1),
    )
    print(f"indexed vdr collection={cfg.qdrant.vdr_collection} pages={len(pages)} mock={cfg.vdr.mock}")


if __name__ == "__main__":
    main()
