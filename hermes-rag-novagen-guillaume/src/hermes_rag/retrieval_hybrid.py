from __future__ import annotations

from dataclasses import dataclass
from math import isclose
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class HybridConfig:
    alpha: float = 0.6
    k: int = 5


def _minmax(scores: Dict[int, float]) -> Dict[int, float]:
    if not scores:
        return {}
    vals = list(scores.values())
    mn, mx = min(vals), max(vals)
    if isclose(mn, mx):
        return {k: 1.0 for k in scores}
    return {k: (v - mn) / (mx - mn) for k, v in scores.items()}


def hybrid_fuse(text_results: List[Tuple[int, float]], vdr_results: List[Tuple[int, float]], alpha: float) -> List[Tuple[int, float]]:
    text = _minmax({cid: s for cid, s in text_results})
    vdr = _minmax({cid: s for cid, s in vdr_results})
    merged = []
    for cid in sorted(set(text) | set(vdr)):
        score = alpha * vdr.get(cid, 0.0) + (1.0 - alpha) * text.get(cid, 0.0)
        merged.append((cid, score))
    merged.sort(key=lambda x: x[1], reverse=True)
    return merged
