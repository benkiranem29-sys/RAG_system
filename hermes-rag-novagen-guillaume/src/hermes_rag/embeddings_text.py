from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


@dataclass(frozen=True)
class TextEmbedderConfig:
    model_name: str = "intfloat/multilingual-e5-large"
    max_length: int = 512
    device: str = "cpu"
    batch_size: int = 8


class E5TextEmbedder:
    def __init__(self, cfg: TextEmbedderConfig):
        self.cfg = cfg
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
        self.model = AutoModel.from_pretrained(cfg.model_name).to(cfg.device).eval()

    @staticmethod
    def _average_pool(last_hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        masked = last_hidden_states.masked_fill(~attention_mask[..., None].bool(), 0.0)
        return masked.sum(dim=1) / attention_mask.sum(dim=1)[..., None]

    def _encode_batch(self, texts: list[str]) -> List[List[float]]:
        with torch.no_grad():
            batch = self.tokenizer(
                texts,
                max_length=self.cfg.max_length,
                padding=True,
                truncation=True,
                return_tensors="pt",
            ).to(self.cfg.device)

            out = self.model(**batch)
            emb = self._average_pool(out.last_hidden_state, batch["attention_mask"])
            emb = F.normalize(emb, p=2, dim=1)
            return emb.cpu().tolist()

    def _encode(self, texts: list[str]) -> List[List[float]]:
        all_embeddings: List[List[float]] = []
        bs = self.cfg.batch_size

        for i in range(0, len(texts), bs):
            batch_texts = texts[i:i + bs]
            batch_embs = self._encode_batch(batch_texts)
            all_embeddings.extend(batch_embs)

            if self.cfg.device.startswith("cuda"):
                torch.cuda.empty_cache()

        return all_embeddings

    def embed_passages(self, passages: Iterable[str]) -> List[List[float]]:
        return self._encode([f"passage: {t}" for t in passages])

    def embed_queries(self, queries: Iterable[str]) -> List[List[float]]:
        return self._encode([f"query: {q}" for q in queries])