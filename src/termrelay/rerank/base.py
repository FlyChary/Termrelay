"""Reranker 协议。

score(query_text, pages) -> list[float]
    返回与 pages **输入顺序对齐**的分数列表（return_scores_only 口径），
    由 pipeline 统一按分降序稳定排序出最终排名。
"""

from __future__ import annotations

from typing import List, Protocol, runtime_checkable

from termrelay.types import PageId


@runtime_checkable
class Reranker(Protocol):
    """重排接口：query_text × pages → 逐页分数（与输入顺序对齐）。"""

    def score(self, query_text: str, pages: List[PageId]) -> List[float]:
        ...


class NoopReranker:
    """恒 0 分重排器：稳定排序下保持池序。

    对应旧实验的"无 rerank"臂（如 lemma 基线 91_hotpotqa_all10：
    sparse top-10 直出，不送 reranker）。
    """

    def score(self, query_text: str, pages: List[PageId]) -> List[float]:
        return [0.0] * len(pages)
