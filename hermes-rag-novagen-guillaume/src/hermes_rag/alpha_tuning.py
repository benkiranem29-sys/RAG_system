from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Tuple

import numpy as np

from .eval_metrics import ndcg_at_k
from .retrieval_hybrid import hybrid_fuse


@dataclass(frozen=True)
class AlphaTuningResult:
    best_alpha: float
    best_ndcg5: float
    curve: List[Tuple[float, float]]


def tune_alpha(
    query_ids: Iterable[int],
    qrels: Dict[int, Dict[int, int]],
    text_search: Callable[[int], List[Tuple[int, float]]],
    vdr_search: Callable[[int], List[Tuple[int, float]]],
    alphas: List[float] | None = None,
    k: int = 5,
) -> AlphaTuningResult:
    alphas = alphas or [round(x, 2) for x in np.linspace(0, 1, 21)]
    curve: List[Tuple[float, float]] = []
    for alpha in alphas:
        scores = []
        for qid in query_ids:
            fused = hybrid_fuse(text_search(qid), vdr_search(qid), alpha=alpha)
            ranking = [cid for cid, _ in fused[:k]]
            scores.append(ndcg_at_k(ranking, qrels.get(qid, {}), k=k))
        curve.append((alpha, float(np.mean(scores))))
    best_alpha, best_ndcg = max(curve, key=lambda x: x[1])
    return AlphaTuningResult(best_alpha=best_alpha, best_ndcg5=best_ndcg, curve=curve)
