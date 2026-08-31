"""核心数据类型：Query / Round1 / PageId。

定义管线各组件间流转的基本结构：
- Query：一条查询（qid、原文、lemma 形态、句向量）
- Round1：首轮 hybrid 召回结果（dense @k 与 sparse-lemma @k 两条通道）
- PageId：段落标识

pid 沿用 wqrag 现有约定 ``"title | heading"``（heading 为空时即 title；
来源 data/schema.py ``Passage.passage_id``），**不改**。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple

import numpy as np

# 段落标识：沿用 "title | heading" 约定（heading 为空时即 title），不要改。
PageId = str


@dataclass
class Query:
    """一条查询。

    Parameters
    ----------
    qid : str
        查询 id（数据集原始 query_id）。
    text : str
        查询原文。
    lemmas : list[str]
        查询词的 lemma 形态（TextPreprocessor.tokenize → t.lemma，
        与 91_hotpotqa_all10 的 lemma 基线口径一致；未去重，
        sparse 检索侧自行 set() 去重）。
    emb : np.ndarray | None
        查询句向量（MiniLM 384d，L2 归一化）。lemma 基线路径可为 None
        （不需要编码器）。
    """

    qid: str
    text: str
    lemmas: List[str]
    emb: np.ndarray | None = None


@dataclass
class Round1:
    """首轮 hybrid 召回结果 R = dense@k ∪ sparse-lemma@k。

    Parameters
    ----------
    pages : list[PageId]
        R 的并集，去重保序（dense 序在前，其后接 sparse 新页；
        与旧 h_pool 逐字一致）。
    dense_scores : list[tuple[PageId, float]]
        dense 通道 top-k（k_dense=0 时为空）。
    sparse_scores : list[tuple[PageId, float]]
        sparse-lemma 通道 top-k（k_sparse=0 时为空）。
    vocab : dict[str, int]
        全局词表 V（sparse 索引的 keyword_to_id）。
    seeds : set[str]
        种子词 = lemmas ∩ V（91/fixture 口径：
        ``{l for l in lemmas if l in keyword_to_id}``）。
    """

    pages: List[PageId]
    dense_scores: List[Tuple[PageId, float]] = field(default_factory=list)
    sparse_scores: List[Tuple[PageId, float]] = field(default_factory=list)
    vocab: Dict[str, int] = field(default_factory=dict)
    seeds: Set[str] = field(default_factory=set)
