from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
from PIL import Image


@dataclass(frozen=True)
class VDRConfig:
    backend: str = "colpali_hf"   # colpali_hf | colpali_engine | colqwen_engine
    model_name: str = "vidore/colpali-v1.3-hf"
    device_map: str = "cuda"
    torch_dtype: str = "float16"
    mock: bool = False


class MockVDREncoder:
    def embed_images(self, images: Sequence[Image.Image]) -> torch.Tensor:
        outs = []
        for img in images:
            arr = np.asarray(img.resize((16, 16))).astype(np.float32)
            flat = arr.mean(axis=-1).reshape(-1)
            base = np.stack([flat[:128] for _ in range(4)], axis=0)
            outs.append(base)
        return torch.tensor(np.stack(outs, axis=0), dtype=torch.float32)

    def embed_queries(self, queries: Sequence[str]) -> torch.Tensor:
        outs = []
        for q in queries:
            seed = sum(ord(c) for c in q)
            rng = np.random.default_rng(seed)
            base = rng.normal(size=(4, 128)).astype(np.float32)
            outs.append(base)
        return torch.tensor(np.stack(outs, axis=0), dtype=torch.float32)


class VDRColVisionEncoder:
    def __init__(self, cfg: VDRConfig):
        self.cfg = cfg
        self.device = cfg.device_map
        self._mock = None

        if cfg.mock:
            self._mock = MockVDREncoder()
            self.model = None
            self.processor = None
            return

        dtype = torch.float16 if cfg.torch_dtype == "float16" else torch.bfloat16

        if cfg.backend == "colpali_hf":
            from transformers import ColPaliForRetrieval, ColPaliProcessor
            self.model = ColPaliForRetrieval.from_pretrained(
                cfg.model_name,
                torch_dtype=dtype,
                device_map=cfg.device_map,
            ).eval()
            self.processor = ColPaliProcessor.from_pretrained(cfg.model_name)
            self.mode = "hf"
            return

        try:
            from colpali_engine.models import ColPali, ColPaliProcessor, ColQwen2, ColQwen2Processor
        except Exception as e:
            raise RuntimeError("colpali-engine requis pour ce backend") from e

        if cfg.backend == "colpali_engine":
            self.model = ColPali.from_pretrained(
                cfg.model_name,
                torch_dtype=dtype,
                device_map=cfg.device_map,
            ).eval()
            self.processor = ColPaliProcessor.from_pretrained(cfg.model_name)
        elif cfg.backend == "colqwen_engine":
            self.model = ColQwen2.from_pretrained(
                cfg.model_name,
                torch_dtype=dtype,
                device_map=cfg.device_map,
            ).eval()
            self.processor = ColQwen2Processor.from_pretrained(cfg.model_name)
        else:
            raise ValueError(f"backend inconnu: {cfg.backend}")

        self.mode = "engine"

    @property
    def is_mock(self) -> bool:
        return self._mock is not None

    def embed_images(self, images: Sequence[Image.Image]) -> torch.Tensor:
        if self._mock is not None:
            return self._mock.embed_images(images)

        with torch.no_grad():
            if self.mode == "hf":
                inputs = self.processor(images=list(images), return_tensors="pt").to(self.model.device)
                out = self.model(**inputs).embeddings
                return out
            else:
                batch = self.processor.process_images(list(images)).to(self.model.device)
                return self.model(**batch)

    def embed_queries(self, queries: Sequence[str]) -> torch.Tensor:
        if self._mock is not None:
            return self._mock.embed_queries(queries)

        with torch.no_grad():
            if self.mode == "hf":
                inputs = self.processor(text=list(queries), return_tensors="pt").to(self.model.device)
                out = self.model(**inputs).embeddings
                return out
            else:
                batch = self.processor.process_queries(list(queries)).to(self.model.device)
                return self.model(**batch)