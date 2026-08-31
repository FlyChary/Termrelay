"""PoolBuilder 协议：把桥接词 + hybrid 结果组装为检索池 P。

← 加新扩池方法只动 pool/ 目录。
"""

from __future__ import annotations

from typing import List, Protocol, runtime_checkable

from termrelay.types import PageId, Query, Round1


@runtime_checkable
class PoolBuilder(Protocol):
    """扩池接口。

    build(query, round1, terms) -> list[PageId]
        terms 为选词组件产出的非种子词（按分降序）；返回去重、
        有确定顺序的池（顺序即"未重排时的排名"）。
    """

    def build(self, query: Query, round1: Round1, terms: List[str]) -> List[PageId]:
        ...
