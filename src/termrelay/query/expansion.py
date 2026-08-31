"""查询扩展配方：QueryBuilder 协议 + 各配方实现。

配方（论文 §6.3）：
- Bare：原始查询，不扩展
- NewOnly：原始词 + 仅新选词（channel_b；主配方，锚点 87.4/58.0/35.4 即此）
- Full：原始词 + 全部桥接词（seeds 字母序 + 非种子分数序）
- SeedsOnly：原始词 + 仅种子词

逐字迁自 diag_exp56_qexp_ablation.py 的 variants 构造（含各配方的
空词表回退差异：NewOnly/SeedsOnly 空则回退原查询，Full 无回退）。
"""

from __future__ import annotations

from typing import List, Protocol, Set, runtime_checkable

from termrelay.types import Query


@runtime_checkable
class QueryBuilder(Protocol):
    """查询扩展接口。

    build(query, terms, seeds) -> str
        terms：选词组件产出的非种子词（按分降序）；
        seeds：round1.seeds（lemmas ∩ V）。
    """

    def build(self, query: Query, terms: List[str], seeds: Set[str]) -> str:
        ...


class Bare(QueryBuilder):
    """Bare：原始查询，不扩展。"""

    def build(self, query: Query, terms: List[str], seeds: Set[str]) -> str:
        return query.text


class NewOnly(QueryBuilder):
    """NewOnly（channel_b）：原始查询 + 仅非种子选词。

    空词表回退原查询（旧 newonly 变体逐字：
    ``q + " " + " ".join(new) if new else q``）。
    """

    def build(self, query: Query, terms: List[str], seeds: Set[str]) -> str:
        if terms:
            return query.text + " " + " ".join(terms)
        return query.text


class Full(QueryBuilder):
    """Full：原始查询 + seeds（字母序）+ 非种子选词（分数降序）。

    旧 full 变体逐字：``q + " " + " ".join(W1)``，W1 = sorted(seeds) +
    非种子 top-5；**无空词表回退**（与 NewOnly/SeedsOnly 不同）。
    """

    def build(self, query: Query, terms: List[str], seeds: Set[str]) -> str:
        w1 = sorted(seeds) + list(terms)
        return query.text + " " + " ".join(w1)


class SeedsOnly(QueryBuilder):
    """SeedsOnly：原始查询 + 仅种子词（字母序）。

    空词表回退原查询（旧 seedsonly 变体逐字）。
    """

    def build(self, query: Query, terms: List[str], seeds: Set[str]) -> str:
        if seeds:
            return query.text + " " + " ".join(sorted(seeds))
        return query.text
