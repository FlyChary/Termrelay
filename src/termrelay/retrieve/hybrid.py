"""首轮召回：R = dense@k ∪ sparse-lemma@k。

dense 通道取 top-k，sparse 通道按 lemma 匹配取 top-k，取并集。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, List

from termrelay.types import PageId, Query, Round1

if TYPE_CHECKING:
    from termrelay.index.dense import DenseIndex
    from termrelay.index.sparse import SparseRetriever


class Round1Builder:
    """首轮 hybrid 召回：R = dense@k_dense ∪ sparse-lemma@k_sparse。

    并集去重保序：dense 序在前，其后接 sparse 新页
    （逐字迁自 diag_bge_reranker.h_pool 的去重逻辑；
    旧 fixture 中 dense/s_lem 深度为 100，本管线默认 10，
    由构造参数控制）。
    """

    def __init__(self, sparse: "SparseRetriever", dense: "DenseIndex | None" = None,
                 sbert_model=None, k_dense: int = 10, k_sparse: int = 10) -> None:
        self.sparse = sparse
        self.dense = dense
        self.sbert_model = sbert_model
        self.k_dense = k_dense
        self.k_sparse = k_sparse

    def build(self, query: "Query") -> "Round1":
        # dense 通道
        if self.dense is not None and self.sbert_model is not None \
                and self.k_dense > 0:
            res = self.dense.query(query.text, self.sbert_model,
                                   top_k=self.k_dense)
            dense_scores: List[tuple] = [(pid, float(sc)) for pid, sc in res[0]]
        else:
            dense_scores = []
        # sparse 通道（retrieve 对 top_k=0 行为未定义，显式跳过）
        if self.k_sparse > 0:
            sparse_results = self.sparse.retrieve(query.lemmas,
                                                  top_k=self.k_sparse)
            sparse_scores: List[tuple] = [(r.passage_id, float(r.score))
                                          for r in sparse_results]
        else:
            sparse_scores = []
        # 并集去重保序：dense 序在前，其后接 sparse 新页（同 h_pool）
        pages: List[PageId] = []
        seen = set()
        for pid, _ in dense_scores:
            if pid not in seen:
                seen.add(pid)
                pages.append(pid)
        for pid, _ in sparse_scores:
            if pid not in seen:
                seen.add(pid)
                pages.append(pid)
        # seeds = lemmas ∩ V（91 脚本口径）
        seeds = {l for l in query.lemmas if l in self.sparse.keyword_to_id}
        return Round1(
            pages=pages,
            dense_scores=dense_scores,
            sparse_scores=sparse_scores,
            vocab=self.sparse.keyword_to_id,
            seeds=seeds,
        )
