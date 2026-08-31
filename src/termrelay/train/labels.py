"""贪心 PRF 标签生成（训练侧标签的唯一来源）。

逐字迁自 wqrag/training/pseudo_label.py 的
``VectorizedGreedyLabeler.generate_prf``（Exp 26 定案、60/76 脚本的在产路径）。

协议要点（论文/step 4 口径）：
- 目标：字典序 argmin (max_t rank_t, Σ_t ln rank_t)——worst 靶优先，
  Σlog 破平（只帮到非 worst 靶的词也能在 worst 不动时被选中，无停滞）。
- 停止条件三者并列：worst ≤ stop_rank **且** |S| ≥ min_total → solved
  （seeds 单独满足时 solved_by_seeds）；无候选能字典序改善 → no_improve；
  加词预算（max_size 次）用尽 → max_size。
- 三词下限（min_total=3）**含 seeds**；未满足时接受本应拒绝的候选
  （min_total_blocks 计数，全量占比 0.08%/0.08%/0.31%）。
- seeds（query lemmas ∩ vocab）免费预置、永不删除、**不占加词预算**
  （max_size 只帽净加词——否则 ~6 个 lemma seeds 会饿死贪心预算）。

不迁（旧实验臂，不在 TermRelay 锚点链路）：generate / generate_batch
（λ-query 单靶贪心）、generate_bridge（Exp 22 intersect 强版）、
query-relevance cascade 与 Exp 22 门控。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

# 60/76 标签脚本的在产参数（逐字）
PRF_PARAMS = dict(min_total=3, max_size=10, stop_rank=5)


@dataclass
class PseudoLabelSample:
    """一条 PRF 标签样本（v3 字段全集）。

    Parameters
    ----------
    label_keywords : list[str]
        最终词集 = seeds ∪ 净加词（贪心序）。
    final_rank : int
        最终 worst 靶 rank（1-based，全语料）。
    stop_reason : str
        solved / solved_by_seeds / no_improve / max_size / no_targets。
    addition_order : list[str]
        净加词（贪心顺序；seeds 不在其中）。
    loo_gains : dict[str, float]
        w → ΔΣlog（LOO；>0 = 去掉变差 = 该词有用）。
    delta_worst : dict[str, int]
        w → Δworst rank（>0 = 去掉使 worst 变差）。
    min_total_blocks : int
        「本应无改进停止、被 min_total 强续」的次数（凑数词计数）。
    """

    query_id: str
    query_text: str
    target_passage_id: str
    label_keywords: List[str] = field(default_factory=list)
    soft_label_keywords: List[str] = field(default_factory=list)
    final_rank: int = -1
    num_iterations: int = 0
    intersect_pool_size: int = -1
    stop_reason: str = ""
    addition_order: List[str] = field(default_factory=list)
    loo_gains: Dict[str, float] = field(default_factory=dict)
    delta_worst: Dict[str, int] = field(default_factory=dict)
    min_total_blocks: int = 0


class GreedyPRFLabeler:
    """贪心 PRF 标签生成器（旧 VectorizedGreedyLabeler 的在产子集）。

    Parameters
    ----------
    sparse_retriever : SparseRetriever
        签名倒排检索器（提供矩阵 M、词表、pid→行号）。
    page_keywords : dict
        ``passage_id → [(keyword, keybert_score), ...]``（本类不直接用，
        保留以与旧构造签名一致；标签候选由调用方从 round-1 签名并集给出）。
    """

    def __init__(self, sparse_retriever, page_keywords: Dict[str, List]) -> None:
        self.retriever = sparse_retriever
        self.page_keywords = page_keywords
        self.M = sparse_retriever.matrix  # csr_matrix (N, V)
        self.kw_to_id = sparse_retriever.keyword_to_id
        self.passage_id_to_idx = sparse_retriever._passage_id_to_idx

    def generate_prf(
        self,
        query_text: str,
        target_passage_ids: List[str],
        candidates: List[str],
        seed_words: List[str],
        min_total: int = 3,
        max_size: int = 10,
        stop_rank: int = 5,
    ) -> PseudoLabelSample:
        """PRF round-2 贪心（Exp 26）：任意候选词表上的联合 worst-rank
        最小化，additive-only。

        - ``seed_words``（query lemmas ∩ vocab）预置 ``selected``，永不删除；
        - ``candidates`` = round-1 签名并集词表（任意词表）；
        - 目标：字典序 (max_t rank_t, Σ_t log rank_t)，argmin——worst 靶优先，
          Σlog 破平，worst 不动时只帮到非 worst 靶的词也能入选（无停滞）；
        - 停止：worst ≤ ``stop_rank`` ∧ |S| ≥ min_total → ``solved``
          （seeds 单独满足 → ``solved_by_seeds``）；无候选字典序改善 →
          ``no_improve``；``max_size`` 次净加词用尽 → ``max_size``。
          ``max_size`` 帽的是 seeds 之上的**净加词**——总帽会让 ~6 个
          lemma seeds 饿死贪心预算（seeds 是给定的，不是选出来的，
          不应占选择预算）；
          stop_rank 默认 5（与 eval @5 对齐）。worst=1 在 n≥2 靶时不可达、
          永不触发；idf 打分线性不饱和，无约束 Σlog 下降会过度延伸、
          抬高干扰页——故按 rank 对齐停止。
        - ``final_rank`` = 最终 worst 靶 rank（1-based，全语料）。
        """
        targets = [t for t in target_passage_ids if t in self.passage_id_to_idx]
        fail = PseudoLabelSample(
            query_id="", query_text=query_text,
            target_passage_id="|".join(target_passage_ids),
            final_rank=-1, stop_reason="no_targets")
        if not targets:
            return fail
        target_idxs = [self.passage_id_to_idx[t] for t in targets]

        # 候选词表：去重（保序），限制在 sparse 词表内
        seen: set = set()
        remaining: List[Tuple[str, int]] = []
        for c in candidates:
            kid = self.kw_to_id.get(c)
            if kid is not None and kid not in seen:
                seen.add(kid)
                remaining.append((c, kid))

        # seeds：additive-only 初始化 selected + base
        N = self.M.shape[0]
        base = np.zeros(N, dtype=np.float32)
        selected: List[str] = []
        seed_kids: set = set()
        for s in seed_words:
            kid = self.kw_to_id.get(s)
            if kid is not None and kid not in seed_kids:
                seed_kids.add(kid)
                selected.append(s)
                base += self.M[:, kid].toarray().ravel()
        remaining = [(w, kid) for w, kid in remaining if kid not in seed_kids]
        n_seed_sel = len(selected)       # seeds 实际入 selected 数（去重后）
        min_total_blocks = 0             # Phase 3 计数器：强塞凑数词次数

        # 候选列全程不变——一次切片
        if remaining:
            D_all = self.M[:, [kid for _, kid in remaining]].toarray()  # (N, C)
        else:
            D_all = np.zeros((N, 0), dtype=np.float32)
        rem_idx = list(range(len(remaining)))

        def worst_sumlog(b: np.ndarray) -> Tuple[int, float]:
            worst, slog = 0, 0.0
            for ti in target_idxs:
                st = b[ti]
                r = int(np.sum(b > st)) + 1
                worst = max(worst, r)
                slog += math.log(r)
            return worst, slog

        w, sl = worst_sumlog(base)
        if w <= stop_rank and len(selected) >= min_total:
            return PseudoLabelSample(
                query_id="", query_text=query_text,
                target_passage_id="|".join(targets),
                label_keywords=selected, final_rank=w,
                num_iterations=len(selected), stop_reason="solved_by_seeds")

        stop_reason = "max_size"
        for _ in range(max_size):  # max_size = 免费 seeds 之上的净加词次数
            if not rem_idx:
                stop_reason = "no_improve"  # 候选用尽
                break
            D = D_all[:, rem_idx]                   # (N, n_rem)
            trial = base[:, None] + D               # (N, n_rem)
            worst_arr = np.zeros(D.shape[1], dtype=np.int64)
            slog_arr = np.zeros(D.shape[1], dtype=np.float64)
            for ti in target_idxs:
                tst = trial[ti, :]
                r = np.sum(trial > tst[np.newaxis, :], axis=0) + 1
                worst_arr = np.maximum(worst_arr, r)
                slog_arr += np.log(r)
            best = int(np.lexsort((slog_arr, worst_arr))[0])  # lex argmin
            bw, bs = int(worst_arr[best]), float(slog_arr[best])
            if bw > w or (bw == w and bs >= sl):
                if len(selected) >= min_total:
                    stop_reason = "no_improve"
                    break
                min_total_blocks += 1    # 本应停止，被 min_total 强制接受此词
            pos = rem_idx[best]
            selected.append(remaining[pos][0])
            base += D_all[:, pos]
            rem_idx.pop(best)
            w, sl = bw, bs
            if w <= stop_rank and len(selected) >= min_total:
                stop_reason = "solved"
                break

        # Phase 3 LOO：最终集 S = seeds ∪ 净加词；逐净加词测边际贡献
        # （去掉该词向量化重算 worst_sumlog = base − 该词列）
        additions = selected[n_seed_sel:]
        loo_gains: Dict[str, float] = {}
        delta_worst: Dict[str, int] = {}
        for aw in additions:
            b_loo = base - self.M[:, self.kw_to_id[aw]].toarray().ravel()
            w_loo, sl_loo = worst_sumlog(b_loo)
            loo_gains[aw] = float(sl_loo - sl)    # >0 = 去掉使 Σlog 变差 = 词有用
            delta_worst[aw] = int(w_loo - w)      # >0 = 去掉使 worst rank 变差
        return PseudoLabelSample(
            query_id="", query_text=query_text,
            target_passage_id="|".join(targets),
            label_keywords=selected, final_rank=w,
            num_iterations=len(selected), stop_reason=stop_reason,
            addition_order=additions, loo_gains=loo_gains,
            delta_worst=delta_worst, min_total_blocks=min_total_blocks)
