from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional

import pandas as pd
from datasets import Dataset, load_dataset


@dataclass(frozen=True)
class CorpusPage:
    corpus_id: int
    doc_id: str
    page_number_in_doc: int
    markdown: str
    image: object | None = None


@dataclass(frozen=True)
class QueryItem:
    query_id: int
    query: str


class ViDoReDataset:
    def __init__(self, split: str = "test"):
        self.split = split
        self.corpus: Dataset = load_dataset("vidore/vidore_v3_pharmaceuticals", "corpus", split=split)
        self.queries: Dataset = load_dataset("vidore/vidore_v3_pharmaceuticals", "queries", split=split)
        self.qrels: Dataset = load_dataset("vidore/vidore_v3_pharmaceuticals", "qrels", split=split)
        self.metadata: Optional[Dataset] = None
        try:
            self.metadata = load_dataset("vidore/vidore_v3_pharmaceuticals", "documents_metadata", split=split)
        except Exception:
            self.metadata = None

    def corpus_pages(self) -> List[CorpusPage]:
        return [
            CorpusPage(
                corpus_id=int(row["corpus_id"]),
                doc_id=str(row["doc_id"]),
                page_number_in_doc=int(row["page_number_in_doc"]),
                markdown=str(row.get("markdown", "")),
                image=row.get("image"),
            )
            for row in self.corpus
        ]

    def query_items(self) -> List[QueryItem]:
        return [QueryItem(query_id=int(row["query_id"]), query=str(row["query"])) for row in self.queries]

    def qrels_dict(self) -> Dict[int, Dict[int, int]]:
        out: Dict[int, Dict[int, int]] = {}
        for row in self.qrels:
            qid = int(row["query_id"])
            cid = int(row["corpus_id"])
            score = int(row["score"])
            out.setdefault(qid, {})[cid] = score
        return out

    def query_text_by_id(self) -> Dict[int, str]:
        return {int(row["query_id"]): str(row["query"]) for row in self.queries}

    def corpus_payloads(self) -> List[dict]:
        payloads = []
        for row in self.corpus:
            payloads.append({
                "corpus_id": int(row["corpus_id"]),
                "doc_id": str(row["doc_id"]),
                "page_number_in_doc": int(row["page_number_in_doc"]),
                "markdown": str(row.get("markdown", "")),
            })
        return payloads

    def eda_frames(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        corpus_df = pd.DataFrame([
            {
                "corpus_id": int(x["corpus_id"]),
                "doc_id": str(x["doc_id"]),
                "page_number_in_doc": int(x["page_number_in_doc"]),
            }
            for x in self.corpus
        ])
        qrels_df = pd.DataFrame([
            {
                "query_id": int(x["query_id"]),
                "corpus_id": int(x["corpus_id"]),
                "score": int(x["score"]),
                "n_boxes": len(x.get("bounding_boxes", [])),
            }
            for x in self.qrels
        ])
        return corpus_df, qrels_df
