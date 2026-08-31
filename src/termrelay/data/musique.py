"""MuSiQue 数据集适配器。

靶 = supporting 段落 pid；κ = 10。
eval 口径（step 3 锚点）：gold = supporting_pids，命中判定 pid 级
（逐字同 diag_exp59 的 gold_of / hit_of musique 分支）。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, List

from termrelay.types import Query

if TYPE_CHECKING:
    from termrelay.index.signatures import TextPreprocessor

KAPPA = 10


def load_dev_queries(dev_path: "str | Path",
                     preprocessor: "TextPreprocessor") -> List[Query]:
    """从 dev_queries.jsonl 逐行重建 Query（emb=None，编码由调用侧补）。"""
    queries: List[Query] = []
    with open(dev_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            e = json.loads(line)
            lemmas = [t.lemma for t in preprocessor.tokenize(e["question"])]
            queries.append(Query(qid=e["query_id"], text=e["question"],
                                 lemmas=lemmas, emb=None))
    return queries


def gold_pids(entry: dict) -> List[str]:
    """eval 靶：supporting_pids 原样（pid 级）。"""
    return list(entry["supporting_pids"])


def hit_at_k(ranked_pids: List[str], gold: List[str], k: int = 10) -> int:
    """All@K（pid 级，逐字同 diag_exp59.hit_of 的 musique 分支）。"""
    return int(set(gold) <= set(ranked_pids[:k]))
