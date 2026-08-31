"""BridgeTermScorer：基于六维特征 + 训练权重的桥接词打分器。

逐字迁自 wqrag/policy/qhead.py 的 QHead（word_feature_dim=6、
page_feature_dim=0 的在用配置），改动按命名对应表：

- QHead → BridgeTermScorer（论文概念层级：学习模块，1158→256→64→1）。
- JudgeHead 不迁（已确认废代码，梯度隔离）；page_feature_encoder /
  page_feature_dim 一并删除（判断头已弃；page_feature_dim=0 时
  QHead 的 state_dict 本就没有它的键，零位移）。
- from_checkpoint 只做旧 ckpt 顶层 ``qhead_state`` → 本模块的映射；
  ckpt 文件名与内部 mlp.* 键名**不改**（键名与 QHead 逐字一致）。
- NormConstants 随 ckpt 走：ckpt 有 ``norm_constants`` 字段则从中读
  （step 4 起训练循环写入）；存量 ckpt 没有该字段，由脚本经
  ``legacy_norm`` 按数据集注入训练时那组常数（from_checkpoint 本身
  数据集无关）。不从 config 读、不在推理期重拟合——无重标定。

select() 实现 TermSelector 协议（返回非种子词、分数降序、长度恰 k），
推理链逐字同 diag_exp56/exp59 的 qhead_select：候选 top-M → 六维特征 →
forward → 非种子 argsort 降序 → top-k。
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from termrelay.select.features import (FeatureContext, NormConstants,
                                       round1_feature_pages)
from termrelay.types import Query, Round1


class BridgeTermScorer(nn.Module):
    """1158 → 256 → 64 → 1 的桥接词打分 MLP。

    每个 (query, 候选词) 对的输入：
        ``[q_emb; w_emb; q_emb * w_emb; feats]``
    （``*`` 为逐元素积；feats = 六维词级统计特征，原值拼接。）

    Parameters
    ----------
    emb_dim : int
        SBERT 句向量维数（MiniLM = 384）。
    n_feats : int
        词级特征维数（六维）。
    hidden : tuple[int, ...]
        MLP 隐层宽度（256, 64）。
    dropout : float
        Dropout 率（0.1）。
    """

    def __init__(self, emb_dim: int = 384, n_feats: int = 6,
                 hidden: Tuple[int, ...] = (256, 64),
                 dropout: float = 0.1) -> None:
        super().__init__()
        self.emb_dim = emb_dim
        self.n_feats = n_feats
        input_dim = emb_dim * 3 + n_feats   # 384*3 + 6 = 1158
        layers: list[nn.Module] = []
        prev_dim = input_dim
        for h in hidden:
            layers.append(nn.Linear(prev_dim, h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = h
        layers.append(nn.Linear(prev_dim, 1))
        self.mlp = nn.Sequential(*layers)
        # 推理/特征归一化用常数；from_checkpoint 会覆盖为 ckpt/legacy 那组
        self.norm_constants = NormConstants()
        # 推理运行期依赖（attach 注入；纯网络用法可不 attach）
        self.candidate_builder = None
        self.feature_ctx: Optional[FeatureContext] = None
        self.encode = None
        self.device = "cpu"
        self.max_candidates = 100

    def forward(self, q_emb: torch.Tensor, w_emb: torch.Tensor,
                feats: torch.Tensor) -> torch.Tensor:
        """打分。

        Parameters
        ----------
        q_emb : torch.Tensor
            (B, emb_dim) 或 (B, N, emb_dim)。
        w_emb : torch.Tensor
            (B, N, emb_dim) 候选词向量。
        feats : torch.Tensor
            (B, N, n_feats) 六维词级特征。

        Returns
        -------
        torch.Tensor
            (B, N) 每个候选词的分数。
        """
        B, N, D = w_emb.shape
        if q_emb.dim() == 2:
            q_emb = q_emb.unsqueeze(1).expand(-1, N, -1)
        x = torch.cat([q_emb, w_emb, q_emb * w_emb, feats], dim=-1)
        return self.mlp(x).squeeze(-1)

    @classmethod
    def from_checkpoint(cls, path: str,
                        legacy_norm: Optional[NormConstants] = None,
                        map_location: str = "cpu") -> "BridgeTermScorer":
        """载入 ckpt。

        存量 ckpt 结构 {epoch,seed,qhead_state,judge_state,metrics}，顶层
        ``qhead_state`` 在此映射到本模块（ckpt 文件与内部 mlp.* 键名不改）；
        step 4 起新训 ckpt 用 ``scorer_state`` + ``norm_constants``。

        常数来源优先级：ckpt["norm_constants"]（新训 ckpt 在场）→
        legacy_norm（脚本按数据集注入训练时那组，存量 ckpt 用）→
        默认（HotpotQA 语料常数，即旧 warmstart_prf_p3.yaml 默认）。
        """
        ck = torch.load(str(path), map_location=map_location,
                        weights_only=False)
        model = cls()
        state = ck.get("scorer_state", ck.get("qhead_state"))
        if state is None:
            raise KeyError(f"ckpt {path} 既无 scorer_state 也无 qhead_state")
        model.load_state_dict(state)
        if "norm_constants" in ck:
            model.norm_constants = NormConstants.from_dict(ck["norm_constants"])
        elif legacy_norm is not None:
            model.norm_constants = legacy_norm
        else:
            model.norm_constants = NormConstants()
        model.eval()
        return model

    def attach(self, candidate_builder, sparse, page_keywords, encode,
               device: str = "cpu",
               max_candidates: int = 100) -> "BridgeTermScorer":
        """挂载推理运行期依赖（select 用）。

        FeatureContext 在此用**本模块的 norm_constants** 构建——归一化常数
        与打分器同源（一致性 by construction，杜绝两处各读各的）。

        Parameters
        ----------
        candidate_builder : HybridCandidateGenerator
            ω(p)·kb 候选词生成（retrieve/candidates.py）。
        sparse : SparseRetriever
            提供 matrix / keyword_to_id（idf 与词表）。
        page_keywords : dict
            pid → [(keyword, kb_score)]。
        encode : callable
            list[str] → (n, emb_dim) float32，L2 归一化句向量。
        device : str
            forward 设备。
        max_candidates : int
            候选词截断 M（旧 cg_cfg["max_candidates"] = 100）。
        """
        self.candidate_builder = candidate_builder
        self.feature_ctx = FeatureContext(sparse.matrix, page_keywords,
                                          sparse.keyword_to_id,
                                          self.norm_constants)
        self.encode = encode
        self.device = device
        self.max_candidates = max_candidates
        return self

    @torch.no_grad()
    def select(self, query: Query, round1: Round1, k: int = 5) -> List[str]:
        """TermSelector 协议：非种子词、分数降序、长度恰 k（候选不足则更短）。

        逐字同旧 qhead_select：非种子索引 keep → logits[keep] →
        argsort(descending) → 前 k 个候选词。
        """
        cands, _ = self.candidate_builder.generate(query.text)
        cands = cands[:self.max_candidates]
        if not cands:
            return []
        w_emb = np.asarray(self.encode(cands), dtype=np.float32)
        r1_pages = round1_feature_pages(round1)
        kw_to_emb = dict(zip(cands, w_emb))
        q_emb = np.asarray(query.emb, dtype=np.float32)
        feats = self.feature_ctx.word_features(cands, r1_pages, q_emb,
                                               kw_to_emb)
        device = self.device
        qt = torch.from_numpy(q_emb).unsqueeze(0).to(device)
        ct = torch.from_numpy(w_emb).unsqueeze(0).to(device)
        wt = torch.from_numpy(feats).unsqueeze(0).to(device)
        logits = self.forward(qt, ct, wt).squeeze(0)
        keep = [j for j, w in enumerate(cands) if w not in round1.seeds]
        if not keep:
            return []
        sub = logits[torch.tensor(keep, device=device)]
        order = torch.argsort(sub, descending=True).cpu().tolist()
        return [cands[keep[j]] for j in order[:k]]
