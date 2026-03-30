from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import torch
from PIL import Image
from qdrant_client.http import models
from tqdm import tqdm

from .qdrant_store import QdrantStore
from .vdr_colpali import VDRColVisionEncoder


@dataclass(frozen=True)
class VDRIndexConfig:
    collection: str = "vidore_vdr"
    dim: int = 128
    original_name: str = "original"
    pooled_name: str = "pooled_rows"


def mean_pool_rows(multivectors: torch.Tensor) -> torch.Tensor:
    if multivectors.ndim != 3:
        raise ValueError("expected [B, N, D]")
    return multivectors.mean(dim=1, keepdim=True)


class VDRRetriever:
    def __init__(self, store: QdrantStore, encoder: VDRColVisionEncoder, cfg: VDRIndexConfig):
        self.store = store
        self.encoder = encoder
        self.cfg = cfg

    def ensure_collection(self) -> None:
        self.store.ensure_multivector_collection(
            self.cfg.collection,
            dim=self.cfg.dim,
            original_name=self.cfg.original_name,
            pooled_name=self.cfg.pooled_name,
        )

    def index_pages(
        self,
        ids: List[int],
        images: Sequence[Image.Image],
        payloads: List[dict],
        batch_size: int = 4,
    ) -> None:
        self.ensure_collection()

        total = len(ids)
        if total == 0:
            print("No VDR pages to index.")
            return

        print(f"Indexing {total} VDR pages with batch_size={batch_size}")

        for start in tqdm(
                range(0, total, batch_size),
                total=(total + batch_size - 1) // batch_size,
                desc="Indexing VDR",
                unit="batch",
                dynamic_ncols=True,
                smoothing=0.1,
        ):
            ids_b = ids[start:start + batch_size]
            img_b = images[start:start + batch_size]
            pl_b = payloads[start:start + batch_size]

            emb = self.encoder.embed_images(img_b)
            pooled = mean_pool_rows(emb)

            vectors = []
            for e, p in zip(emb, pooled):
                vectors.append(
                    {
                        self.cfg.original_name: e.cpu().tolist(),
                        self.cfg.pooled_name: p.cpu().tolist(),
                    }
                )

            self.store.upsert_named_vectors(self.cfg.collection, ids_b, vectors, pl_b)

            if start % max(batch_size * 100, 1) == 0:
                print(f"Processed {min(start + batch_size, total)}/{total} pages")

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def search(self, query: str, k: int = 5, candidates: int = 50) -> list[tuple[int, float]]:
        q_emb = self.encoder.embed_queries([query])[0].cpu().tolist()

        stage1_result = self.store.client.query_points(
            collection_name=self.cfg.collection,
            query=q_emb,
            using=self.cfg.pooled_name,
            limit=candidates,
            with_payload=False,
        )
        stage1 = stage1_result.points
        cand_ids = [p.id for p in stage1]

        if not cand_ids:
            return []

        reranked_result = self.store.client.query_points(
            collection_name=self.cfg.collection,
            query=q_emb,
            using=self.cfg.original_name,
            limit=k,
            query_filter=models.Filter(
                must=[models.HasIdCondition(has_id=cand_ids)]
            ),
            with_payload=True,
        )
        reranked = reranked_result.points

        return [(int(p.id), float(p.score)) for p in reranked]