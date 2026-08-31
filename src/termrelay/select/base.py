"""TermSelector 协议：从候选词中选出桥接词集合。

口径（论文概念层级）：
- 完整方法/系统 = TermRelay（pipeline.py）
- 学习模块 = BridgeTermScorer（scorer.py，1158→256→64→1 MLP）
- 模块接口 = TermSelector（本文件；启发式基线也实现它）
"""

from __future__ import annotations

from typing import Protocol, List, runtime_checkable

from termrelay.types import Query, Round1


@runtime_checkable
class TermSelector(Protocol):
    """选词接口。

    select(query, round1, k) -> list[str]
        返回**非种子**词（与 round1.seeds 无交集）、按分数降序、
        长度恰为 k。SeedsOnly 基线例外：返回空 list（不选非种子词）。
    """

    def select(self, query: Query, round1: Round1, k: int = 5) -> List[str]:
        ...
