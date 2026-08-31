"""指标：All@K / pool coverage / achievement。

step 1 迁 All@K（title 级口径，91/diag_bge_reranker 原样）；
pool coverage / achievement 在后续步骤补齐。
"""

from __future__ import annotations

from typing import List, Tuple


def page_title(pid: str) -> str:
    """pid → title。pid = "title | heading"（heading 为空时即 title）。

    逐字迁自 diag_bge_reranker._page_title：pid.split(" | ")[0]。
    """
    return pid.split(" | ")[0]


def all_at_k(pids: List[str], target_pids: List[str], k: int = 10) -> int:
    """All@K（title 级，逐字迁自 diag_bge_reranker.acc_add）：
    top-K 页的 title 集合包含**全部**靶 title 记 1，缺一个为 0。
    靶以 title 级匹配（target_pids 的 title ∈ top-K 的 title 集合）。
    """
    titles_in = {page_title(x) for x in pids[:k]}
    tts = [page_title(t) for t in target_pids]
    hits = sum(1 for t in tts if t in titles_in)
    return int(hits == len(tts))


def all_at_k_pct(pairs: List[Tuple[List[str], List[str]]], k: int = 10) -> float:
    """pct(all@k 命中数, n) × 100，与旧 pct() 口径一致：a / max(b, 1) * 100.0。
    pairs: list[tuple[list[str] (top-K 页), list[str] (靶 pids)]]。
    """
    a = sum(all_at_k(pids, targets, k) for pids, targets in pairs)
    b = len(pairs)
    return a / max(b, 1) * 100.0
