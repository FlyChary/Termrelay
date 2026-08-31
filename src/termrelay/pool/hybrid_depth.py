"""纯 hybrid K 池：仅按首轮 hybrid 深度 K 截断（基线，ckpt 无关）。

迁自 diag_bge_reranker.h_pool：dense K ∪ sparse-lemma K（去重，dense 序在前）。
"""

from __future__ import annotations

from typing import List

from termrelay.types import PageId, Query, Round1


class HybridDepthPool:
    """build(query, round1, terms) -> round1.pages 原样返回（round1 已按 K 截断）。

    round1 的 K 截断发生在 Round1Builder（k_dense/k_sparse），本池不再截断；
    terms 被忽略（本基线不用词）。
    """

    def build(self, query: Query, round1: Round1, terms: List[str]) -> List[PageId]:
        return list(round1.pages)
