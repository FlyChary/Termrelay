"""RRF（Reciprocal Rank Fusion，k = 60）公共实现。

page_matched 基线与 hybrid 组件共用。

两个入口：
- reciprocal_rank_fusion：分数级融合（(doc_id, score) 输入），
  迁自 wqrag/retrieval/hybrid.py；
- rrf_fuse：仅 pid 列表输入，同分裁决 (−分, 最佳单路 rank, pid)
  （迁自 diag_bge_reranker.rrf_fuse；page_matched 用）。
"""

from __future__ import annotations

from typing import List, Tuple


def reciprocal_rank_fusion(
    rankings: List[List[Tuple[str, float]]],
    weights: List[float] | None = None,
    k: int = 60,
    top_k: int = 100,
) -> List[Tuple[str, float]]:
    """Reciprocal Rank Fusion to merge results from multiple rankers.

    Formula:
        score(d) = Σ_i weight_i / (k + rank_i(d))

    Parameters
    ----------
    rankings : list[list[tuple[str, float]]]
        Each ranker's results as [(doc_id, score), ...] sorted by rank.
    weights : list[float], optional
        Weight for each ranker (default: equal weights).
    k : int
        RRF smoothing constant (default: 60).
    top_k : int
        Number of fused results to return.

    Returns
    -------
    list[tuple[str, float]]
        Fused [(doc_id, rrf_score), ...] sorted by rrf_score descending.
    """
    if weights is None:
        weights = [1.0] * len(rankings)
    assert len(weights) == len(rankings), (
        f"weights ({len(weights)}) must match rankings ({len(rankings)})"
    )

    scores: dict[str, float] = {}
    for ranker_idx, ranking in enumerate(rankings):
        w = weights[ranker_idx]
        for rank, (doc_id, _) in enumerate(ranking):
            scores[doc_id] = scores.get(doc_id, 0.0) + w / (k + rank + 1)

    sorted_results = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return sorted_results[:top_k]


def rrf_fuse(rankings: list[list[str]], k: int, top_n: int = 5) -> list[str]:
    """RRF：score(p) = Σ 1/(k + rank_1based)；同分裁决 (−分, 最佳单路 rank, pid)。"""
    score: dict[str, float] = {}
    best: dict[str, int] = {}
    for ranking in rankings:
        for r0, pid in enumerate(ranking):
            r1 = r0 + 1
            score[pid] = score.get(pid, 0.0) + 1.0 / (k + r1)
            if pid not in best or r1 < best[pid]:
                best[pid] = r1
    order = sorted(score, key=lambda x: (-score[x], best[x], x))
    return order[:top_n]
