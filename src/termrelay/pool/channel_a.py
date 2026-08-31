"""Channel A 双档池：P_S = σ45 ∪ h5（浅层）、P_D = σ50 ∪ h50（深层）。

逐字迁自 diag_exp43/exp56/exp59 的池构造（同构造同顺序）：

- σ = sparse.retrieve(W1, top_k=100)；W1 = seeds（字母序）+ 非种子选词
  （分数降序），即旧 vocab3 / W1（vocab_a 的落地）。
- h5  = dedup(dense@5 序 + sparse-lemma@5 序)
- h50 = dedup(dense@50 序 + sparse-lemma@50 序)
- P_S（旧 m45）= dedup(σ45 + h5)   —— σ 序在前
- P_D（旧 u50/union）= dedup(h50 + σ50) —— h 序在前（exp35 u_pool 同构）

dense/sparse 通道分数取自 Round1 的 dense_scores / sparse_scores
（Round1Builder 需以 k_dense≥50、k_sparse≥50 构建）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, List

from termrelay.types import PageId, Query, Round1

if TYPE_CHECKING:
    from termrelay.index.sparse import SparseRetriever


def _dedup(pids: List[PageId]) -> List[PageId]:
    """去重保序（旧 dedup 逐字）。"""
    out, seen = [], set()
    for x in pids:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


class ChannelAPool:
    """Channel A 双档池构造器。

    Parameters
    ----------
    sparse : SparseRetriever
        σ 通道：sparse.retrieve(W1, top_k=100)。
    tier : str
        "s" → P_S = dedup(σ45 + h5)；"d" → P_D = dedup(h50 + σ50)。
    """

    def __init__(self, sparse: "SparseRetriever", tier: str = "d") -> None:
        if tier not in ("s", "d"):
            raise ValueError(f"tier 只能是 's'/'d'，收到 {tier!r}")
        self.sparse = sparse
        self.tier = tier

    def build(self, query: Query, round1: Round1,
              terms: List[str]) -> List[PageId]:
        # W1 = seeds 字母序 + 非种子选词（分数降序，来自 selector）
        w1 = sorted(round1.seeds) + list(terms)
        s_c3 = [r.passage_id for r in self.sparse.retrieve(w1, top_k=100)]
        dense = round1.dense_scores
        sp = round1.sparse_scores
        if self.tier == "s":
            h5 = _dedup([pid for pid, _ in dense[:5]] +
                        [pid for pid, _ in sp[:5]])
            return _dedup(s_c3[:45] + h5)
        h50 = _dedup([pid for pid, _ in dense[:50]] +
                     [pid for pid, _ in sp[:50]])
        return _dedup(h50 + s_c3[:50])
