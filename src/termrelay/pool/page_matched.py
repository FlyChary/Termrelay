"""Page-matched 池：RRF 融合截到 n_q（exp78 的 A-off 格）。

逐字迁自 diag_exp78_page_matched_interaction.py 的 hybrid ranking +
hybrid_pm 构造：

- 两路 = dense@200 + sparse-lemma@200（DEPTH=200，n_q ≤ |h50|+50 ≤ 150 < 200）
- RRF k=60：score(p) = Σ_route 1/(k + rank_1based)；
  同分裁决 (−融合分, 最佳单路 1-based rank, pid)——exp32 同约定，
  实现复用 retrieve/fusion.rrf_fuse
- n_q = |P_D(q)|（同 query 的 Channel A 深池大小，调用方传入）；
  A-off 池 = RRF 全序 [:n_q]——页数与 A-on 格逐 query 匹配
- B-off/B-on 共享该池；两个 B-on 格用**同一组**五词（调用方保证）
- shortfall（RRF 候选 < n_q）：旧实验 0 个 query×seed

与 PoolBuilder 协议的差异：build 额外需要 n_q（page-matched 的定义使然，
n_q 来自同一 query 的 P_D 大小，无法从 round1/terms 单独推出）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, List, Sequence, Tuple

from termrelay.retrieve.fusion import rrf_fuse
from termrelay.types import PageId, Query, Round1

if TYPE_CHECKING:
    from termrelay.index.dense import DenseIndex
    from termrelay.index.sparse import SparseRetriever

RRF_K = 60
DEPTH = 200    # hybrid ranking 每路深度


class PageMatchedPool:
    """RRF 融合池构造器（截到调用方给定的 n_q）。

    Parameters
    ----------
    dense / sparse / sbert_model
        两路深检索依赖（dense@DEPTH 需要编码器）。
    depth : int
        每路深度（200）。
    k : int
        RRF 常数（60）。
    """

    def __init__(self, dense: "DenseIndex", sparse: "SparseRetriever",
                 sbert_model, depth: int = DEPTH, k: int = RRF_K) -> None:
        self.dense = dense
        self.sparse = sparse
        self.sbert_model = sbert_model
        self.depth = depth
        self.k = k

    def routes(self, query: Query) -> Tuple[List[PageId], List[PageId]]:
        """两路深检索 pid 序（dense@depth、sparse-lemma@depth）。"""
        d = self.dense.query(query.text, self.sbert_model, top_k=self.depth)[0]
        d_pids = [pid for pid, _ in d]
        s_pids = [r.passage_id for r in
                  self.sparse.retrieve(query.lemmas, top_k=self.depth)]
        return d_pids, s_pids

    def build_from_routes(self, d_pids: Sequence[PageId],
                          s_pids: Sequence[PageId], n_q: int) -> List[PageId]:
        """RRF 融合（同分裁决见 fusion.rrf_fuse）截到 n_q。"""
        return rrf_fuse([list(d_pids), list(s_pids)], k=self.k, top_n=n_q)

    def build(self, query: Query, round1: Round1, terms: List[str],
              n_q: int) -> List[PageId]:
        """单查询现算两路（批量场景建议外置 routes 缓存，见 ablation_axb）。"""
        d_pids, s_pids = self.routes(query)
        return self.build_from_routes(d_pids, s_pids, n_q)
