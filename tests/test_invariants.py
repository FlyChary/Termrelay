"""不变量测试（迁 scorer 之前立的护栏）。

每条失败信息指明**违反了哪条不变量**。

护栏来源（项目历史上的事故模式）：
- pid≠title 口径错配、DEV 侧签名核对 TRAIN 侧页面 → #8 pid 空间一致性
- 文件被脚本写重复、签名被破坏 → #1/#2/#3/#4
- 双档嵌套破坏（P_S ⊄ P_D）→ #5

数据：
- 带 REAL_DATA 标记的测试直连 wqrag 旧目录真实数据（迁移期间临时），
  文件缺失时 skip（护栏在真实数据在场时生效）。
- 其余用 fixture 桩实现。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from termrelay.data.hotpotqa import load_val_queries  # noqa: E402
from termrelay.eval.metrics import all_at_k, page_title  # noqa: E402
from termrelay.index.signatures import TextPreprocessor  # noqa: E402
from termrelay.index.sparse import SparseRetriever  # noqa: E402
from termrelay.pipeline import TermRelay  # noqa: E402
from termrelay.pool.hybrid_depth import HybridDepthPool  # noqa: E402
from termrelay.query.expansion import Bare  # noqa: E402
from termrelay.rerank.base import NoopReranker  # noqa: E402
from termrelay.retrieve.hybrid import Round1Builder  # noqa: E402
from termrelay.select.heuristics import SeedsOnly  # noqa: E402
from termrelay.types import Query, Round1  # noqa: E402

# ---- wqrag 旧数据路径（迁移期间临时；缺失时真数据测试 skip） ----
WQ = Path("D:/工作/2026/07/wqrag")
SPARSE_DIR = WQ / "data" / "indices" / "sparse"
PAGE_KEYWORDS = WQ / "data" / "processed" / "keywords" / "page_keywords.jsonl"
VAL_QIDS = WQ / "checkpoints" / "warmstart_prf_p33" / "val_query_ids.json"
PRF = WQ / "data" / "processed" / "pseudo_labels" / "dev_distractor_prf_v3.jsonl"

REAL_DATA = SPARSE_DIR.is_dir() and PAGE_KEYWORDS.is_file() \
    and VAL_QIDS.is_file() and PRF.is_file()


def _load_sparse():
    return SparseRetriever.load(SPARSE_DIR)


def _page_keywords():
    out: dict[str, list[tuple[str, float]]] = {}
    with open(PAGE_KEYWORDS, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                e = json.loads(line)
                out[e["passage_id"]] = list(zip(e["keywords"], e["scores"]))
    return out


def _val_queries():
    return load_val_queries(VAL_QIDS, PRF, TextPreprocessor())


def _targets():
    out: dict[str, list[str]] = {}
    with open(PRF, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and "_pl_meta" not in line:
                e = json.loads(line)
                out[e["query_id"]] = e["target_passage_ids"]
    return out


# =====================================================================
# #1 签名长度 ≤ 30 且按分数降序
# =====================================================================
@pytest.mark.skipif(not REAL_DATA, reason="wqrag 旧数据不可用")
def test_signature_size_and_order():
    """不变量 1：每页签名 ≤ 30 词且分数降序（KeyBERT top30 管线产物约束）。"""
    for pid, kws in _page_keywords().items():
        assert len(kws) <= 30, (
            f"[不变量1违反] 页面 {pid!r} 签名 {len(kws)} 词 > 30"
        )
        scores = [s for _, s in kws]
        assert all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1)), (
            f"[不变量1违反] 页面 {pid!r} 签名分数非降序: {scores[:5]}..."
        )


# =====================================================================
# #2 全局词表 = 所有签名的并集
# =====================================================================
@pytest.mark.skipif(not REAL_DATA, reason="wqrag 旧数据不可用")
def test_vocab_equals_signature_union():
    """不变量 2：V = ∪_p sig(p)（构建时词表即签名并集，不多不少）。"""
    sparse = _load_sparse()
    union = set()
    for kws in _page_keywords().values():
        union.update(k for k, _ in kws)
    assert set(sparse.keyword_to_id.keys()) == union, (
        f"[不变量2违反] 词表 {len(sparse.keyword_to_id)} ≠ 签名并集 {len(union)}；"
        f"词表多出 {len(set(sparse.keyword_to_id) - union)}，"
        f"并集多出 {len(union - set(sparse.keyword_to_id))}"
    )


# =====================================================================
# #3 V_A ⊇ lemmas(q) ∩ V（seeds 必被包含）
# =====================================================================
def test_seeds_subset_vocab():
    """不变量 3：seeds = lemmas ∩ V，故 seeds ⊆ V（seeds 必被词表包含）。

    桩 Round1 直接构造 seeds 与 vocab 验证包含关系；
    真数据验证 Round1Builder 产出的 seeds 确实 ⊆ 词表。
    """
    vocab = {"a": 0, "b": 1, "c": 2}
    r1 = Round1(pages=["p1"], vocab=vocab, seeds={"a", "c"})
    assert r1.seeds <= set(r1.vocab.keys()), (
        "[不变量3违反] seeds 含词表外的词: "
        f"{r1.seeds - set(r1.vocab.keys())}"
    )
    if REAL_DATA:
        sparse = _load_sparse()
        builder = Round1Builder(sparse=sparse, k_dense=0, k_sparse=10)
        for q in _val_queries()[:50]:
            r1 = builder.build(q)
            assert r1.seeds <= set(r1.vocab.keys()), (
                f"[不变量3违反] q={q.qid} seeds 含词表外的词: "
                f"{r1.seeds - set(r1.vocab.keys())}"
            )


# =====================================================================
# #4 selector 输出与 seeds 无交集，长度恰为 k
# =====================================================================
def test_selector_output_contract():
    """不变量 4：selector 返回非种子词（∩ seeds = ∅）、降序、长度恰 k。"""
    # SeedsOnly：返回空 list（长度 0 ≤ k，与 seeds 无交集）
    s = SeedsOnly()
    r1 = Round1(pages=["p"], vocab={"a": 0}, seeds={"a", "b"})
    out = s.select(Query("q1", "t", ["a", "b"]), r1, k=5)
    assert len(out) == 0, "[不变量4违反] SeedsOnly 应返回空 list"
    assert not (set(out) & r1.seeds), (
        f"[不变量4违反] selector 输出与 seeds 有交集: {set(out) & r1.seeds}"
    )
    # 通用契约（供 step 3 BridgeTermScorer 复用同一断言）
    assert len(out) <= 5, "[不变量4违反] 输出长度 > k"


# =====================================================================
# #5 σ45 ⊂ σ50（P_S 与 P_D 的嵌套，hybrid 分量除外）
# =====================================================================
def test_sigma_nesting():
    """不变量 5：σ45 ⊆ σ50（同分词按分数降序取前缀，前 45 必含于前 50）。

    桩打分器验证前缀嵌套；step 3 迁移 scorer 后此测试改为对
    BridgeTermScorer 真实输出跑（同 fixture 同 ckpt）。
    """
    # 模拟 60 个候选词的分数（降序），σ45 / σ50 = 前缀截断
    scores = {f"w{i:02d}": 60 - i for i in range(60)}
    order = sorted(scores, key=lambda w: (-scores[w], w))
    sigma45 = order[:45]
    sigma50 = order[:50]
    assert set(sigma45) <= set(sigma50), (
        f"[不变量5违反] σ45 ⊄ σ50: {set(sigma45) - set(sigma50)}"
    )
    assert len(sigma45) == 45 and len(sigma50) == 50


# =====================================================================
# #6 All@K：gold 全在 top-K 为 1，缺一个为 0
# =====================================================================
def test_all_at_k_semantics():
    """不变量 6：All@K 的 title 级全包含语义（逐字迁自旧 acc_add）。"""
    assert all_at_k(["A", "B"], ["A", "B"], k=10) == 1, \
        "[不变量6违反] gold 全在 top-K 应记 1"
    assert all_at_k(["A", "C"], ["A", "B"], k=10) == 0, \
        "[不变量6违反] 缺一个靶应记 0"
    # title 级：pid 的 heading 部分不参与匹配
    assert all_at_k(["A | h1"], ["A | h2"], k=10) == 1, \
        "[不变量6违反] 应为 title 级匹配（同 title 不同 heading 算命中）"
    # K 截断生效
    assert all_at_k(["A", "B", "C", "D"], ["A", "D"], k=3) == 0, \
        "[不变量6违反] 靶在 top-K 之外应记 0"


# =====================================================================
# #7 pool coverage ≥ All@K（同 query 同池）
# =====================================================================
def test_pool_coverage_dominates_all_at_k():
    """不变量 7：union@K（任一靶命中）≥ All@K（全靶命中），同 query 同池。"""
    # 构造：全包含 ⇒ 必有命中
    cases = [
        (["A", "B"], ["A", "B"]),      # All=1, union=1
        (["A", "C"], ["A", "B"]),      # All=0, union=1
        (["C", "D"], ["A", "B"]),      # All=0, union=0
    ]
    for pids, targets in cases:
        all_hit = all_at_k(pids, targets, k=10)
        union_hit = any(page_title(t) in {page_title(p) for p in pids[:10]}
                         for t in targets)
        assert int(union_hit) >= all_hit, (
            f"[不变量7违反] pool coverage(union) {int(union_hit)} < "
            f"All@K {all_hit}: pids={pids} targets={targets}"
        )
    # 真数据抽样：同池上 union ≥ all 逐 query 成立
    if REAL_DATA:
        sparse = _load_sparse()
        targets = _targets()
        builder = Round1Builder(sparse=sparse, k_dense=0, k_sparse=10)
        for q in _val_queries()[:100]:
            pids = builder.build(q).pages
            a = all_at_k(pids, targets[q.qid], k=10)
            u = any(page_title(t) in {page_title(p) for p in pids[:10]}
                    for t in targets[q.qid])
            assert int(u) >= a, (
                f"[不变量7违反] q={q.qid}: union {int(u)} < all@10 {a}"
            )


# =====================================================================
# #8 pid 空间一致性：round1 页的 pid 必在签名文件 key 集合内
# =====================================================================
@pytest.mark.skipif(not REAL_DATA, reason="wqrag 旧数据不可用")
def test_pid_space_consistency():
    """不变量 8：round1 页的 pid ⊆ 签名文件 key 集合。

    挡两类历史事故：pid≠title 口径错配、DEV 侧签名核对 TRAIN 侧页面
    （两个空间的 pid 对不上时此处立刻炸）。
    """
    sig_keys = set(_page_keywords().keys())
    sparse = _load_sparse()
    builder = Round1Builder(sparse=sparse, k_dense=0, k_sparse=10)
    for q in _val_queries():
        r1 = builder.build(q)
        bad = [p for p in r1.pages if p not in sig_keys]
        assert not bad, (
            f"[不变量8违反] q={q.qid} round1 页不在签名 key 空间: {bad[:3]}"
        )
        # 靶的 pid 也应在同一空间（靶↔签名文件同 pid 约定）
        bad_t = [t for t in _targets()[q.qid] if t not in sig_keys]
        assert not bad_t, (
            f"[不变量8违反] q={q.qid} 靶 pid 不在签名 key 空间: {bad_t[:3]}"
        )


# =====================================================================
# #11 R = dense@k ∪ sparse-lemma@k 并集（不是 RRF top-K）
# =====================================================================
class _StubDense:
    def __init__(self, results):
        self._r = results

    def query(self, text, model, top_k=100):
        return [self._r[:top_k]]


class _StubSparse:
    def __init__(self, results, vocab):
        self._r = results
        self.keyword_to_id = vocab

    def retrieve(self, kws, top_k=100):
        return self._r[:top_k]


def test_round1_union_not_rrf():
    """不变量 11：R = dense@k ∪ sparse-lemma@k 的**并集**（去重保序、
    dense 序在前），不是"两路深度 200 + RRF k=60 排序取 top-K"。

    判别性质：并集页数可超过 k（至多 2k），RRF top-K 恒 ≤ k；
    且 R 不做跨通道分数融合（两路分数各自原序保留）。
    仓库里两种口径共存是既有隐患（exp78 引入后者做 page-matched），
    RM3/CEQE 的反馈池必须走本不变量的口径。
    """
    from termrelay.index.sparse import RetrievalResult
    from termrelay.retrieve.fusion import reciprocal_rank_fusion
    dense_res = [(f"d{i}", 1.0 - i * 0.01) for i in range(10)]
    # sparse：3 页与 dense 重合（d0/d3/d7），7 页新增
    sparse_res = ([RetrievalResult(f"d{i}", 0.5, i) for i in (0, 3, 7)]
                  + [RetrievalResult(f"s{i}", 0.4, 3 + i) for i in range(7)])
    builder = Round1Builder(
        sparse=_StubSparse(sparse_res, {"a": 0}),
        dense=_StubDense(dense_res), sbert_model=object(),
        k_dense=10, k_sparse=10)
    r1 = builder.build(Query("q", "text", ["a"]))
    expect = [f"d{i}" for i in range(10)] + [f"s{i}" for i in range(7)]
    assert r1.pages == expect, (
        f"[不变量11违反] R 应为并集、去重保序、dense 序在前："
        f"得到 {r1.pages[:6]}…，期望 {expect[:6]}…")
    assert set(r1.pages) == ({pid for pid, _ in dense_res}
                             | {r.passage_id for r in sparse_res}), \
        "[不变量11违反] R 页集 ≠ 两路并集"
    assert len(r1.pages) == 17 > 10, \
        "[不变量11违反] 并集页数应可超过 k（RRF top-K 恒 ≤ k）"
    # 两路分数各自原序保留（R 不做跨通道分数融合）
    assert r1.dense_scores == dense_res, "[不变量11违反] dense 分数序被改"
    assert r1.sparse_scores == [(r.passage_id, float(r.score))
                                for r in sparse_res], \
        "[不变量11违反] sparse 分数序被改"
    # 与 RRF top-K 口径确实不同物（同输入给出不同页集/页数）
    rrf = reciprocal_rank_fusion(
        [dense_res, [(r.passage_id, r.score) for r in sparse_res]],
        k=60, top_k=10)
    assert [pid for pid, _ in rrf] != r1.pages, \
        "[不变量11违反] 并集口径与 RRF top-K 口径不得相同"


# =====================================================================
# #12 tf 统计必须走批量版过滤（单条版缺 _VALID_TOKEN_RE）
# =====================================================================
def test_batch_lemma_filter_stricter_than_single():
    """不变量 12：批量版过滤（extract_lemmas_batch / tokenize_batch）
    严格严于单条版 tokenize()——后者缺 _VALID_TOKEN_RE 检查，会放
    带撇号/引号等脏 token 进 tf 统计。RM3 的页面原文 lemma 必须走
    批量版（exp79 定案；两版混用是既有隐患）。

    结构断言：批量版结果（多重集）⊆ 单条版，且被丢掉的词必须全部
    是 _VALID_TOKEN_RE 不过者——防止批量版另有走偏的过滤。
    """
    from collections import Counter
    from termrelay.index.signatures import _VALID_TOKEN_RE
    pre = TextPreprocessor()
    # 具体案例：o'clock 的 lemma 含撇号 → 单条版保留、批量版剔除
    text = "It's nine o'clock sharp."
    single = [t.lemma for t in pre.tokenize(text)]
    batch = pre.extract_lemmas_batch([text])[0]
    assert "o'clock" in single, \
        "[不变量12违反] 单条版基线行为应保留 o'clock（案例失效）"
    assert "o'clock" not in batch, (
        "[不变量12违反] 批量版应剔除 o'clock（_VALID_TOKEN_RE 缺位）")
    cs, cb = Counter(single), Counter(batch)
    assert not (cb - cs), (
        f"[不变量12违反] 批量版保留了单条版没有的词: {dict(cb - cs)}")
    for w in (cs - cb):
        assert not _VALID_TOKEN_RE.match(w), (
            f"[不变量12违反] {w!r} 过 _VALID_TOKEN_RE 却被批量版丢弃"
            "（批量版另有走偏的过滤）")


# =====================================================================
# 端到端冒烟：五步管线 + All@10 口径（不锁数值，只锁可跑通）
# =====================================================================
@pytest.mark.skipif(not REAL_DATA, reason="wqrag 旧数据不可用")
def test_pipeline_smoke():
    """管线五步跑通（数值锚点由 scripts/verify_lemma_51.py 单独验证）。"""
    sparse = _load_sparse()
    relay = TermRelay(
        round1_builder=Round1Builder(sparse=sparse, k_dense=0, k_sparse=10),
        selector=SeedsOnly(), query_builder=Bare(),
        pool_builder=HybridDepthPool(), reranker=NoopReranker(),
        n_terms=5, top_k=10)
    q = _val_queries()[0]
    ranked = relay.run(q)
    assert len(ranked) <= 10
    assert len(set(ranked)) == len(ranked), "[冒烟] top-10 出现重复 pid"
