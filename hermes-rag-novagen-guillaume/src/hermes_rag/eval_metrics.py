from __future__ import annotations

import math
from typing import Dict, List


def dcg_at_k(ranking: List[int], qrels: Dict[int, int], k: int = 5) -> float:
    score = 0.0
    for i, doc_id in enumerate(ranking[:k], start=1):
        rel = qrels.get(doc_id, 0)
        if rel > 0:
            score += (2 ** rel - 1) / math.log2(i + 1)
    return score


def ndcg_at_k(ranking: List[int], qrels: Dict[int, int], k: int = 5) -> float:
    ideal = sorted(qrels.values(), reverse=True)[:k]
    idcg = 0.0
    for i, rel in enumerate(ideal, start=1):
        idcg += (2 ** rel - 1) / math.log2(i + 1)
    if idcg == 0.0:
        return 0.0
    return dcg_at_k(ranking, qrels, k) / idcg
