"""启发式选词基线：seeds-only / random / idf-matched / cosine。

§6.2 六臂词源消融（diag_exp47_kw_necessity.py）的选词臂迁移：
- SeedsOnly（① 纯 seeds，返回空 list，协议特例）
- RandomFromScorer（② ranks 1-50 / ⑤ ranks 6-50）
- IdfMatchedRandom（④ idf 匹配随机，ranks 6-50）
- CosineTop（⑥ query 余弦 top-5）

⚠ 随机臂的采样宇宙是 **scorer 的 top-50 非种子词**（query 侧信息跨度
与 scorer 对齐，让对比更难），不是全候选表/全词表均匀抽。
scorer 臂（③ QHead top-5）= BridgeTermScorer.select 本身，不在此文件。

复现约定：rng 按 (seed, round, cell) 播种（旧 ``random.Random(
f"exp47-s{S}-r{r}-{c}")``），且状态跨 query 流动——调用方须以同一
rng 实例按旧查询顺序逐 query 调 select。
"""

from __future__ import annotations

import random
from typing import Dict, List

import numpy as np

from termrelay.types import Query, Round1


class SeedsOnly:
    """① 纯 seeds：不选任何非种子词（返回空 list，长度 0，协议特例）。"""

    def select(self, query: Query, round1: Round1, k: int = 5) -> List[str]:
        return []


class RandomFromScorer:
    """②/⑤ 随机臂：从 scorer 的 top-50 非种子词里抽（别搬成全候选均匀抽）。

    Parameters
    ----------
    scorer : BridgeTermScorer
        提供 top-50 非种子词（select(q, r1, k=50)，logit 降序）。
    rng : random.Random
        按 (seed, round, cell) 播种；状态跨 query 流动（旧实验同）。
    ranks : str
        "1-50"（② c2：可碰 top-5）或 "6-50"（⑤ c5：排除 top-5）。
    """

    def __init__(self, scorer, rng: random.Random,
                 ranks: str = "6-50") -> None:
        if ranks not in ("1-50", "6-50"):
            raise ValueError(f"ranks 只能是 '1-50'/'6-50'，收到 {ranks!r}")
        self.scorer = scorer
        self.rng = rng
        self.ranks = ranks

    def select(self, query: Query, round1: Round1, k: int = 5) -> List[str]:
        top50 = self.scorer.select(query, round1, k=50)
        if self.ranks == "1-50":                     # c2
            return self.rng.sample(top50, min(k, len(top50))) if top50 else []
        U = top50[k:]                                # c5：ranks 6-50
        if len(U) >= k:
            return self.rng.sample(U, k)
        rest = U if U else top50                     # 边缘兜底
        return self.rng.sample(rest, min(k, len(rest))) if rest else []


class IdfMatchedRandom:
    """④ idf 匹配随机：对 scorer top-5 逐词（贪心序）在 ranks 6-50 内找
    idf 最近词（平手以 rng 随机序裁决）；不足时 6-50 剩余随机补。

    Parameters
    ----------
    scorer / rng : 同 RandomFromScorer。
    idf_vec : np.ndarray
        语料 idf 向量（features.build_idf(sparse.matrix)，与 log_idf
        特征单调等价）。
    kw_to_id : dict
        词表（sparse.keyword_to_id）。
    """

    def __init__(self, scorer, rng: random.Random, idf_vec: np.ndarray,
                 kw_to_id: Dict[str, int]) -> None:
        self.scorer = scorer
        self.rng = rng
        self.idf_vec = idf_vec
        self.kw_to_id = kw_to_id

    def select(self, query: Query, round1: Round1, k: int = 5) -> List[str]:
        top50 = self.scorer.select(query, round1, k=50)
        top5 = top50[:k]
        U = top50[k:]                                # ranks 6-50
        U2 = [u for u in U if u in self.kw_to_id]
        tgts = [float(self.idf_vec[self.kw_to_id[w]]) for w in top5
                if w in self.kw_to_id]
        picked: List[str] = []
        used: set = set()
        for t in tgts:
            cand = [(abs(float(self.idf_vec[self.kw_to_id[u]]) - t),
                     self.rng.random(), u)
                    for u in U2 if u not in used]
            if not cand:
                break
            cand.sort(key=lambda x: (x[0], x[1]))
            used.add(cand[0][2])
            picked.append(cand[0][2])
        if len(picked) < k:                          # 不足：6-50 剩余随机补
            rest = [u for u in (U if U else top50) if u not in used]
            if rest:
                picked += self.rng.sample(rest, min(k - len(picked),
                                                    len(rest)))
        return picked


class CosineTop:
    """⑥ query 余弦 top-k：round-1 签名并集词表内（剔 seeds），
    按 cos(query, word) 降序取前 k（平手按词字典序）。

    域 = dense@10 ∪ sparse@10 页签名并集 ∩ V（与标签文件 vocab 同构造；
    ⚠ 不是 round1 全 50 深度的页集）。ckpt/采样双无关。

    Parameters
    ----------
    page_keywords : dict
        pid → [(keyword, kb_score)]。
    kw_to_emb : dict
        词 → 句向量（调用方预编码，覆盖域内词）。
    """

    def __init__(self, page_keywords: Dict[str, List],
                 kw_to_emb: Dict[str, np.ndarray]) -> None:
        self.page_keywords = page_keywords
        self.kw_to_emb = kw_to_emb

    def select(self, query: Query, round1: Round1, k: int = 5) -> List[str]:
        pids10 = ({pid for pid, _ in round1.dense_scores[:10]}
                  | {pid for pid, _ in round1.sparse_scores[:10]})
        domain = sorted({kw for pid in pids10
                         for kw, _ in self.page_keywords.get(pid, [])
                         if kw in round1.vocab})
        qe = np.asarray(query.emb, dtype=np.float32)
        nq = float(np.linalg.norm(qe)) or 1.0
        scored = []
        for w in domain:
            if w in round1.seeds or w not in self.kw_to_emb:
                continue
            we = self.kw_to_emb[w]
            cos = float(qe @ we / (nq * (float(np.linalg.norm(we)) or 1.0)))
            scored.append((cos, w))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [w for _, w in scored[:k]]
