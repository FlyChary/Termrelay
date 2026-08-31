"""RM3 选词器：经典伪相关反馈（原文 tf 统计）。

逐字迁自 wqrag/scripts/diag_exp79_rm3_selector.py 的 rm3_select
（exp79 验证：五项检查 + 3b + λ 不变性，100 条 sanity 通过；
验收锚 = reports/exp79_step1_sample100.jsonl）。

方法出处 = RM3（Relevance Model with Robust Interpolation，
Lavrenko & Croft 2001 谱系的 Lucene/Anserini 标准实现口径）。
与 select/heuristics.py 的消融臂（random / cosine / idf-matched /
seeds-only）地位不同：那是论文内部消融用的简单臂，本文件是有文献
出处的对照方法，故独立成文件。

term score（exp79 定案协议）：
    score(w) = Σ_{d∈R} ω(d) · tf_lemma(w, d),   w ∈ 候选表 ∩ V \\ S

三条硬约束（exp79 用血换来的；护栏 = tests/test_invariants.py #11/#12）：
1. 反馈池 R = dense-10 ∪ sparse-lemma-10 的**并集**（论文口径，
   取自 round1.dense_scores[:10] / sparse_scores[:10]），不是
   exp78 的"两路深度 200 + RRF k=60 排序取 top-K"。
2. tf 统计用**批量版**过滤规则（extract_lemmas_batch，含
   _VALID_TOKEN_RE）；单条版 tokenize() 缺那个正则，会混进带引号、
   撇号的脏 token（实测 o'clock）。
3. 文档先验 ω(p) = Σ_paths 1/(1 + rank_path(p))（0-based rank），
   与 HybridCandidateGenerator 逐字同，**不引入** RRF k=60 常数。

λ 说明：RM3 混合权重 λ 下，V\\S 上 query 模型 q(w) ≡ 0（query
lemmas ∩ V 全是 seeds，已被候选可行集排除），score_λ = (1−λ)·fb
只是正缩放，不改相对顺序（exp79 λ=0.5/0.9 实测 top-5 逐位一致），
故 select 不含 λ。

输出 = 恰好 k 个非种子词（可行候选不足则更短），同分裁决
(−score, 词形)——确定性。
"""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Callable, Dict, List

from termrelay.types import Query, Round1

if TYPE_CHECKING:
    from termrelay.index.signatures import TextPreprocessor
    from termrelay.retrieve.candidates import HybridCandidateGenerator


class RM3Selector:
    """RM3 选词（原文 tf × ω 排名），实现 TermSelector 协议。

    Parameters
    ----------
    candidate_builder : HybridCandidateGenerator
        候选词表（50/50 双路页 → 签名并集 → ω·kb 排序），与
        BridgeTermScorer / CEQESelector 同一候选表。
    preprocessor : TextPreprocessor
        页面原文批量 lemmatize（tf 统计用；走批量版过滤规则）。
    text_of : callable
        pid → 页面正文（与签名抽取、rerank 同源的 Passage.text）。
    max_candidates : int
        候选词截断 M（旧 cg_cfg["max_candidates"] = 100）。
    k_fb : int
        反馈 R 每路深度（论文口径 = 10）。
    """

    def __init__(self, candidate_builder: "HybridCandidateGenerator",
                 preprocessor: "TextPreprocessor",
                 text_of: Callable[[str], str],
                 max_candidates: int = 100, k_fb: int = 10) -> None:
        self.candidate_builder = candidate_builder
        self.preprocessor = preprocessor
        self.text_of = text_of
        self.max_candidates = max_candidates
        self.k_fb = k_fb
        self._tf_cache: Dict[str, Counter] = {}

    # ------------------------------------------------------------------
    # tf 统计（批量版过滤规则；逐页惰性缓存，跨 query 复用）
    # ------------------------------------------------------------------
    def warm_pids(self, pids: List[str]) -> None:
        """批量预热：一次 spaCy 把缺失页的 tf 全算出（旧脚本口径：
        全局去重后一次 extract_lemmas_batch）。结果与逐页算逐字相同。"""
        missing = sorted({p for p in pids if p not in self._tf_cache})
        if not missing:
            return
        lem_docs = self.preprocessor.extract_lemmas_batch(
            [self.text_of(pid) for pid in missing])
        for pid, lems in zip(missing, lem_docs):
            self._tf_cache[pid] = Counter(lems)

    def _tf(self, pid: str) -> Counter:
        tf = self._tf_cache.get(pid)
        if tf is None:
            lems = self.preprocessor.extract_lemmas_batch(
                [self.text_of(pid)])[0]
            tf = Counter(lems)
            self._tf_cache[pid] = tf
        return tf

    # ------------------------------------------------------------------
    # TermSelector 协议
    # ------------------------------------------------------------------
    def select(self, query: Query, round1: Round1, k: int = 5) -> List[str]:
        """非种子词、分数降序、长度恰 k（可行候选不足则更短）。

        逐字同旧 rm3_select：
        - ω(p) = Σ_paths 1/(1+rank0)（dense 路在前、sparse 路在后累加，
          迭代序 = 插入序，浮点累加顺序不可改）；
        - fb = Σ ω·tf（Counter 迭代序 = 词在原文首现序，不可改）；
        - 可行集 = 候选表 \\ seeds ∩ V；top-k 按 (−fb, 词形)。
        """
        cands, _ = self.candidate_builder.generate(query.text)
        cands = cands[:self.max_candidates]
        d10 = round1.dense_scores[:self.k_fb]
        s10 = round1.sparse_scores[:self.k_fb]
        omega: Dict[str, float] = {}
        for route in (d10, s10):
            for r0, (pid, _sc) in enumerate(route):
                omega[pid] = omega.get(pid, 0.0) + 1.0 / (r0 + 1)
        fb: Dict[str, float] = {}
        for pid, w_pid in omega.items():
            tf = self._tf(pid)
            if not tf:
                continue
            for w, c in tf.items():
                fb[w] = fb.get(w, 0.0) + w_pid * c
        cands_adm = [w for w in cands
                     if w not in round1.seeds and w in round1.vocab]
        return sorted(cands_adm, key=lambda w: (-fb.get(w, 0.0), w))[:k]
