"""TermRelay 管线：把五个组件串起来。

顺序：
1. Round1Builder  首轮召回（dense@k ∪ sparse-lemma@k）
2. TermSelector   选词（seeds 之外的桥接词，降序，恰 n_terms 个）
3. QueryBuilder   查询扩展（Bare / NewOnly / Full / SeedsOnly）
4. PoolBuilder    扩池（σ ∪ h 双档 / 纯 hybrid K / GAR / page-matched）
5. Reranker       重排（恒分稳定排序 = 无重排）

无隐式全局状态：所有组件由构造注入。
"""

from __future__ import annotations

from typing import List

from termrelay.types import PageId, Query


class TermRelay:
    """完整方法/系统（论文概念层级中的 TermRelay）。

    Parameters
    ----------
    round1_builder : Round1Builder
        首轮召回组件。
    selector : TermSelector
        选词组件（学习模块 BridgeTermScorer 或启发式基线）。
    query_builder : QueryBuilder
        查询扩展配方。
    pool_builder : PoolBuilder
        扩池组件。
    reranker : Reranker
        重排组件（NoopReranker = 无重排）。
    n_terms : int
        选词数量（旧 nonseed_quota，恒 5）。
    top_k : int
        最终返回的页深度（评测 All@K 的 K，默认 10）。
    """

    def __init__(self, round1_builder, selector, query_builder, pool_builder,
                 reranker, n_terms: int = 5, top_k: int = 10) -> None:
        self.round1_builder = round1_builder
        self.selector = selector
        self.query_builder = query_builder
        self.pool_builder = pool_builder
        self.reranker = reranker
        self.n_terms = n_terms
        self.top_k = top_k

    def run(self, query: Query) -> List[PageId]:
        """五步依次调用，返回重排后的 top-K 页。"""
        # 1. 首轮召回
        round1 = self.round1_builder.build(query)
        # 2. 选词
        terms = self.selector.select(query, round1, k=self.n_terms)
        # 3. 查询扩展
        query_text = self.query_builder.build(query, terms, round1.seeds)
        # 4. 扩池
        pool = self.pool_builder.build(query, round1, terms)
        # 5. 重排（分数与池输入顺序对齐；恒分稳定排序 = 池序）
        scores = self.reranker.score(query_text, pool)
        ranked = sorted(zip(scores, pool), key=lambda x: -x[0])
        return [pid for _, pid in ranked[:self.top_k]]
