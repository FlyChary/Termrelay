"""TwoWikiMH 数据集适配器。

靶 = 每个 gold 标题的首个 pid；κ = 10（标签生成口径，step 4 用）。
eval 口径（step 3 锚点）：gold = gold_pids 映射到 title、按出现顺序去重
（逐字同 diag_exp59 的 gold_of），命中判定 title 级。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List

from termrelay.types import Query

if TYPE_CHECKING:
    from termrelay.index.signatures import TextPreprocessor

KAPPA = 10


def load_dev_queries(dev_path: "str | Path",
                     preprocessor: "TextPreprocessor") -> List[Query]:
    """从 dev_queries.jsonl 逐行重建 Query（emb=None，编码由调用侧补）。

    lemmas = [t.lemma for t in preprocessor.tokenize(question)]
    （逐字同 diag_exp59 的 lemmas 构造）。
    """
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


def gold_titles(entry: dict, pid2title: Dict[str, str]) -> List[str]:
    """eval 靶：gold_pids → titles，跳过缺失，按出现顺序去重
    （逐字同 diag_exp59.gold_of 的 2wiki 分支）。"""
    seen, out = set(), []
    for pid in entry["gold_pids"]:
        t = pid2title.get(pid)
        if t is not None and t not in seen:
            seen.add(t)
            out.append(t)
    return out


def hit_at_k(ranked_pids: List[str], gold: List[str],
             pid2title: Dict[str, str], k: int = 10) -> int:
    """All@K（title 级，逐字同 diag_exp59.hit_of 的 2wiki 分支）。"""
    titles = {pid2title.get(x) for x in ranked_pids[:k]}
    return int(all(g in titles for g in gold))
