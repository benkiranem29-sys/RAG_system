from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

try:
    from qdrant_client import QdrantClient
    from qdrant_client.http import models
except Exception:  # pragma: no cover
    QdrantClient = None
    models = None


@dataclass(frozen=True)
class QdrantConfig:
    url: str = "http://localhost:6333"
    api_key: Optional[str] = None
    timeout: int = 300


class QdrantStore:
    def __init__(self, cfg: QdrantConfig):
        if QdrantClient is None:
            raise RuntimeError("qdrant-client n'est pas installé")
        self.client = QdrantClient(
            url=cfg.url,
            api_key=cfg.api_key,
            timeout=cfg.timeout,
        )

    def ensure_dense_collection(self, name: str, dim: int) -> None:
        if self.client.collection_exists(name):
            return
        self.client.create_collection(
            collection_name=name,
            vectors_config=models.VectorParams(
                size=dim,
                distance=models.Distance.COSINE,
            ),
        )

    def ensure_multivector_collection(
        self,
        name: str,
        dim: int,
        original_name: str = "original",
        pooled_name: str = "pooled_rows",
    ) -> None:
        if self.client.collection_exists(name):
            return
        self.client.create_collection(
            collection_name=name,
            vectors_config={
                original_name: models.VectorParams(
                    size=dim,
                    distance=models.Distance.COSINE,
                    multivector_config=models.MultiVectorConfig(
                        comparator=models.MultiVectorComparator.MAX_SIM,
                    ),
                    hnsw_config=models.HnswConfigDiff(m=0),
                ),
                pooled_name: models.VectorParams(
                    size=dim,
                    distance=models.Distance.COSINE,
                    multivector_config=models.MultiVectorConfig(
                        comparator=models.MultiVectorComparator.MAX_SIM,
                    ),
                ),
            },
        )

    def upsert_dense(
        self,
        collection: str,
        ids: List[int],
        vectors: List[List[float]],
        payloads: List[Dict[str, Any]],
    ) -> None:
        points = [
            models.PointStruct(id=int(i), vector=v, payload=p)
            for i, v, p in zip(ids, vectors, payloads)
        ]
        self.client.upsert(collection_name=collection, points=points, wait=True)

    def upsert_named_vectors(
        self,
        collection: str,
        ids: List[int],
        vectors: List[Dict[str, Any]],
        payloads: List[Dict[str, Any]],
    ) -> None:
        points = [
            models.PointStruct(id=int(i), vector=v, payload=p)
            for i, v, p in zip(ids, vectors, payloads)
        ]
        self.client.upsert(collection_name=collection, points=points, wait=True)

    def search_dense(self, collection: str, query_vector: list[float], limit: int = 5):
        result = self.client.query_points(
            collection_name=collection,
            query=query_vector,
            limit=limit,
            with_payload=True,
        )
        return result.points