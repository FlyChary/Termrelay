"""HotpotQA 数据集适配器。

靶 = supporting-fact 标题；κ = 5。

step 1 提供 load_val_queries：从 PRF 标签 jsonl（7405 行，含 val）与
val_query_ids.json（741 qid，exp35 fixture 同源）重建 Query 列表。
step 3 补 load_passage_texts：rerank 正文（pid → text）。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List

from termrelay.types import Query

if TYPE_CHECKING:
    from termrelay.index.signatures import TextPreprocessor

KAPPA = 5


def load_passage_texts(raw_json_path: "str | Path") -> Dict[str, str]:
    """pid → 正文（rerank 用）。

    逐字同 diag_bge_reranker.Texts 的构造：hotpot dev distractor 的
    context 逐条 (title, sentences) → pid = title（heading 恒空），
    text = " ".join(sentences)，首见优先（passage_map 语义）。
    """
    with open(raw_json_path, encoding="utf-8") as f:
        raw = json.load(f)
    texts: Dict[str, str] = {}
    for item in raw:
        for title, sentences in item.get("context", []):
            texts.setdefault(title, " ".join(sentences))
    return texts


def passage_text(texts: Dict[str, str], pid: str) -> str:
    """pid → 正文查找（Texts.get 语义：pid 直查，缺失按 title 兜底，
    再缺失返回空串）。"""
    t = texts.get(pid)
    if t is not None:
        return t
    return texts.get(pid.split(" | ")[0], "")


def load_val_queries(val_qids_path: "str | Path", prf_path: "str | Path",
                     preprocessor: "TextPreprocessor") -> List[Query]:
    """从 val_query_ids.json + PRF jsonl 重建 741 条 val Query。

    逐字对应 diag_exp36_budget_match.build_fixtures 的加载部分：
    - val_qids = json.load(val_qids_path)["query_ids"]
    - prf jsonl 逐行 json.loads，跳过空行与含 "_pl_meta" 的行，prf[e["query_id"]] = e
    - lemmas = [t.lemma for t in preprocessor.tokenize(row["query_text"])]
    - 按 val_qids 顺序返回 Query(qid, text=row["query_text"], lemmas=lemmas, emb=None)
    """
    with open(val_qids_path, encoding="utf-8") as f:
        val_qids = list(json.load(f)["query_ids"])
    prf: dict[str, dict] = {}
    with open(prf_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and "_pl_meta" not in line:
                e = json.loads(line)
                prf[e["query_id"]] = e
    queries: List[Query] = []
    for qid in val_qids:
        row = prf[qid]  # qid 缺失 → KeyError（fail-fast，带 qid）
        lemmas = [t.lemma for t in preprocessor.tokenize(row["query_text"])]
        queries.append(Query(qid=qid, text=row["query_text"],
                             lemmas=lemmas, emb=None))
    return queries
