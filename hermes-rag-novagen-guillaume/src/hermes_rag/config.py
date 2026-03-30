from __future__ import annotations

from pathlib import Path
from typing import Optional

import yaml
from pydantic import BaseModel, Field


class PathsConfig(BaseModel):
    data_dir: str = "data/vidore"
    audit_dir: str = "audit"
    outputs_dir: str = "outputs"


class QdrantSection(BaseModel):
    url: str = "http://localhost:6333"
    api_key: Optional[str] = None
    text_collection: str = "vidore_text"
    vdr_collection: str = "vidore_vdr"


class RetrievalSection(BaseModel):
    top_k: int = 5
    candidate_pool: int = 50
    alpha: float = 0.6


class TextSection(BaseModel):
    model_name: str = "intfloat/multilingual-e5-large"
    max_length: int = 512
    device: str = "cpu"


class VDRSection(BaseModel):
    enabled: bool = True
    mock: bool = False
    backend: str = "colpali"
    model_name: str = "vidore/colpali-v1.3"
    device_map: str = "cpu"
    torch_dtype: str = "float16"


class AgentSection(BaseModel):
    max_iterations: int = 4
    uncertainty_threshold: float = 0.45
    escalation_keywords: list[str] = Field(default_factory=list)


class LoggingSection(BaseModel):
    audit_path: str = "audit/events.jsonl"
    hash_path: str = "audit/last_hash.txt"


class ProjectSection(BaseModel):
    name: str = "hermes-vidore-agentic-rag"
    seed: int = 42


class AppConfig(BaseModel):
    project: ProjectSection = Field(default_factory=ProjectSection)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    qdrant: QdrantSection = Field(default_factory=QdrantSection)
    retrieval: RetrievalSection = Field(default_factory=RetrievalSection)
    text: TextSection = Field(default_factory=TextSection)
    vdr: VDRSection = Field(default_factory=VDRSection)
    agent: AgentSection = Field(default_factory=AgentSection)
    logging: LoggingSection = Field(default_factory=LoggingSection)

    def ensure_dirs(self) -> None:
        for p in [self.paths.data_dir, self.paths.audit_dir, self.paths.outputs_dir]:
            Path(p).mkdir(parents=True, exist_ok=True)


def load_config(path: str | Path) -> AppConfig:
    with open(path, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f)
    cfg = AppConfig.model_validate(data)
    cfg.ensure_dirs()
    return cfg
