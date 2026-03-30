from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

from tqdm import tqdm

from .embeddings_text import E5TextEmbedder
from .qdrant_store import QdrantStore


@dataclass(frozen=True)
class TextRetrievalConfig:
    collection: str = "vidore_text"
    dim: int = 768
    upsert_batch_size: int = 64


class TextRetriever:
    def __init__(self, store: QdrantStore, embedder: E5TextEmbedder, cfg: TextRetrievalConfig):
        self.store = store
        self.embedder = embedder
        self.cfg = cfg

    def ensure_collection(self) -> None:
        self.store.ensure_dense_collection(self.cfg.collection, self.cfg.dim)

    def index_pages(self, ids: list[int], passages: list[str], payloads: list[dict]) -> None:
        self.ensure_collection()

        bs = self.cfg.upsert_batch_size

        for i in tqdm(range(0, len(ids), bs), desc="Indexing text batches"):
            ids_b = ids[i:i + bs]
            passages_b = passages[i:i + bs]
            payloads_b = payloads[i:i + bs]

            vectors_b = self.embedder.embed_passages(passages_b)
            self.store.upsert_dense(self.cfg.collection, ids_b, vectors_b, payloads_b)

    def search(self, query: str, k: int = 5) -> List[Tuple[int, float, dict]]:
        qv = self.embedder.embed_queries([query])[0]
        hits = self.store.search_dense(self.cfg.collection, qv, limit=k)
        return [(int(h.id), float(h.score), dict(h.payload or {})) for h in hits]