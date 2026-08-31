"""六维特征提取 + NormConstants。

词级 6 维：log_idf / pool_df / max_dense / max_sparse / kb_max / cos_qw。
逐字迁自 wqrag/policy/word_features.py（Exp 31 Phase 2 共享特征模块，
训练与 eval 同一实现——一致性 by construction）。改动仅两处：

1. 归一化常数从模块级全局变量改为 NormConstants 对象，由 FeatureContext
   实例携带（旧代码 eval 侧靠运行时改写模块全局变量 `wf.IDF_MAX = cal[...]`，
   新代码由脚本按数据集注入，机制等价、无重标定）。
2. 不迁（已确认废代码，只喂判断头 JudgeHead）：query_features 及其常数
   DENSE_GAP_DIV / DENSE_STD_DIV / N_SEEDS_DIV / POOL_SIZE_DIV、
   JUDGE_LABEL / JUDGE_MASKED。

归一化常数全部语料级固定（Step 0 经验范围定标）：不依赖 batch 统计 →
训练/eval 无漂移、无泄漏。AUC 单调不变，常数只影响网络优化尺度。

特征归一化范围与 NormConstants 随 checkpoint 往返（invariant #9 / #10）。
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Dict, List, Optional, Sequence

import numpy as np

WORD_FEATURE_DIM = 6
WORD_FEATURE_NAMES = ("log_idf", "pool_df", "max_dense",
                      "max_sparse", "kb_max", "cos_qw")


@dataclass
class NormConstants:
    """语料级固定归一化常数（Step 0 定标锚）。

    默认值 = HotpotQA 语料常数（configs/warmstart_prf_p3.yaml 默认，
    即 exp39 家族训练/推理用的那组）。2wiki/musique 由脚本从
    checkpoints/warmstart_exp50_{ds}/split.json 的 calibration 段注入。
    """

    c_idf: float = 11.413        # idf 全库最大（旧 IDF_MAX）
    c_kb: float = 0.8687         # page_keywords 全库最大 kb 分（旧 KB_CORPUS_MAX）
    c_sp: float = 2.72           # log1p(max_sparse p99=14.15)（旧 SPARSE_LOG1P_DIV）

    def to_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, d: dict) -> "NormConstants":
        """逐字段取值（保留 np 标量原样，ckpt 往返逐位相同，invariant #10）。"""
        return cls(**{f.name: d[f.name] for f in fields(cls)})


def build_idf(sparse_matrix) -> np.ndarray:
    """idf 向量重建（pseudo_label.py:239-240 同款 getnnz 模式）。"""
    nnz = sparse_matrix.getnnz(axis=0)
    n_pages = sparse_matrix.shape[0]
    return (np.log((n_pages + 1) / (nnz + 1)) + 1.0).astype(np.float32)


def sparse_norm(x: float, c_sp: float) -> float:
    """max_sparse 归一：min(log1p(max(x,0)) / c_sp, 1.0)。"""
    return float(min(np.log1p(max(float(x), 0.0)) / c_sp, 1.0))


class FeatureContext:
    """训练侧/eval 侧各构建一次的共享上下文（idf + 页面签名 + 词表 + 常数）。"""

    def __init__(self, sparse_matrix, page_keywords: Dict[str, List],
                 kw_to_id: Dict[str, int],
                 consts: Optional[NormConstants] = None) -> None:
        self.idf = build_idf(sparse_matrix)
        self.page_keywords = page_keywords
        self.kw_to_id = kw_to_id
        self.consts = consts if consts is not None else NormConstants()

    def word_features(self, vocab: Sequence[str],
                      round1_pages: Sequence[dict],
                      q_emb: np.ndarray,
                      kw_to_emb: Dict[str, np.ndarray]) -> np.ndarray:
        """词级 6 维 → (len(vocab), WORD_FEATURE_DIM)。

        round1_pages = [{pid, dense_score|None, sparse_score|None}]
        （60 脚本 v2 落盘格式；None = 该页只中单路）。
        词不在任何 pool 页签名中 → agg 派生维全 0（eval 候选 ⊂ 训练 vocab
        98%，仅 2% 深位词触发，保守缺省）。
        """
        c = self.consts
        n_pool = max(len(round1_pages), 1)
        # kw → [页数, max_dense, max_sparse, max_kb]
        agg: Dict[str, list] = {}
        for page in round1_pages:
            ds = page.get("dense_score")
            ss = page.get("sparse_score")
            for kw, kb in self.page_keywords.get(page["pid"], []):
                a = agg.setdefault(kw, [0, None, None, 0.0])
                a[0] += 1
                if ds is not None and (a[1] is None or ds > a[1]):
                    a[1] = ds
                if ss is not None and (a[2] is None or ss > a[2]):
                    a[2] = ss
                if kb > a[3]:
                    a[3] = kb
        F = np.zeros((len(vocab), WORD_FEATURE_DIM), dtype=np.float32)
        for i, w in enumerate(vocab):
            a = agg.get(w)
            kid = self.kw_to_id.get(w)
            li = (float(self.idf[kid]) / c.c_idf) if kid is not None else 0.0
            pd_ = (a[0] / n_pool) if a else 0.0
            md = min(max(a[1] if (a and a[1] is not None) else 0.0, 0.0), 1.0)
            ms = sparse_norm(a[2] if (a and a[2] is not None) else 0.0, c.c_sp)
            km = min((a[3] if a else 0.0) / c.c_kb, 1.0)
            emb = kw_to_emb.get(w)
            cos = float(np.dot(q_emb, emb)) if emb is not None else 0.0
            F[i] = (li, pd_, md, ms, km, cos)
        return F


def round1_feature_pages(round1, k: int = 10) -> List[dict]:
    """Round1 → 特征输入 round1_pages（dense@k ∪ sparse-lemma@k）。

    逐字同构造：三处锚点路径（60 标签落盘 / exp56 hotpot / exp59 xdata）
    均为 {pid, dense_score|None, sparse_score|None}、pid 字典序排序。
    """
    d = {pid: float(sc) for pid, sc in round1.dense_scores[:k]}
    s = {pid: float(sc) for pid, sc in round1.sparse_scores[:k]}
    return [{"pid": pid, "dense_score": d.get(pid), "sparse_score": s.get(pid)}
            for pid in sorted(set(d) | set(s))]


def word_features_extreme(q_emb: np.ndarray, w_emb: np.ndarray,
                          df: int, pool_size: int, kb_score: float,
                          dense_score: float, sparse_score: float,
                          consts: Optional[NormConstants] = None) -> np.ndarray:
    """单个词的六维特征（极端输入用，护栏 invariant #9）。

    与 FeatureContext.word_features 同一组归一化公式：
    - log_idf：idf(df)/c_idf，idf 按语料大小 = pool_size 计
      （df=1 → 最稀有词，idf 取该语料下的最大量级），截到 [0,1]
    - pool_df：词命中的池页比例 df/pool_size
    - max_dense / max_sparse / kb_max：同 word_features 的截断归一
    - cos_qw：q_emb·w_emb（两向量均 L2 归一 → ∈ [-1,1]，不截断）
    """
    c = consts if consts is not None else NormConstants()
    f = np.zeros(WORD_FEATURE_DIM, dtype=np.float32)
    idf = float(np.log((pool_size + 1) / (max(df, 0) + 1)) + 1.0)
    f[0] = min(idf / c.c_idf, 1.0)
    f[1] = min(max(df, 0) / max(pool_size, 1), 1.0)
    f[2] = min(max(float(dense_score), 0.0), 1.0)
    f[3] = sparse_norm(sparse_score, c.c_sp)
    f[4] = min(max(float(kb_score), 0.0) / c.c_kb, 1.0)
    f[5] = float(np.dot(q_emb, w_emb))
    return f


def norm_constants_from_ckpt(ckpt_path: str) -> NormConstants:
    """从 checkpoint 读 NormConstants（invariant #10）。

    ckpt 结构约定：{"qhead_state": ..., "norm_constants": {c_idf, c_kb, c_sp}}。
    step 4 起训练循环把常数写进 ckpt，此后 from_checkpoint 严格只从 ckpt 读。
    """
    import torch
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    return NormConstants.from_dict(ck["norm_constants"])
