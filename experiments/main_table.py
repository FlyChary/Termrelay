"""Table 2：主表（TermRelay S/D vs 基线）。薄脚本，只做配置组合。

迁自 94/exp56/exp59/exp77-step3 的主表装配（逐数据集格集见下），全部
通过 termrelay 组件组装：Round1Builder / BridgeTermScorer / ChannelAPool
/ HybridDepthPool / Bare / NewOnly / runner.rerank。

格集（All@5 与 All@10，3 种子逐种子报，mean±std 汇总）：
  lemma         = sparse-lemma top-10，无 rerank（κ 深度基线）
  pure_sparse   = W1 词 sparse top-10，无 rerank（QHead 词表最简形态）
  m45           = P_S = σ45 ∪ h5 + Bare rerank（TermRelay-S，成本档）
  m45_qexp      = P_S + NewOnly rerank（TermRelay-S + qexp）
  union         = P_D = σ50 ∪ h50 + Bare rerank（TermRelay-D）
  union_qexp    = P_D + NewOnly rerank（TermRelay-D + qexp，效果档头条行）
  h50 / h100    = 纯 hybrid K + Bare rerank（对照）

参考锚（termrelay.tex Table 2，All@10 mean±SD ddof=0；逐字见 ANCHORS.md）：
  hotpotqa（warmstart_prf_p77，c_sp=2.740578）：
    lemma 51.0 / pure sparse 64.3±0.5 / S 79.5±0.2 / S+qexp 80.3±0.3 /
    D 85.9±0.2 / D+qexp 87.4±0.3（逐种子 87.7/87.0/87.3）
  2wiki（warmstart_exp50_2wiki，c_sp=split.json）：
    lemma 24.3 / pure sparse 47.6±0.2 / S 50.3±0.3 / S+qexp 57.6±0.4 /
    D 46.9±0.2（⚠ 低于 S，论文"深层池在 2Wiki 净有害"结论来源，非异常）/
    D+qexp 58.0±0.3
  musique（warmstart_exp50_musique）：
    lemma 6.8 / pure sparse 18.8±1.0 / S 29.8±0.8 / S+qexp 31.1±1.4 /
    D 33.0±0.3 / D+qexp 35.4±0.5

用法：python experiments/main_table.py [--datasets hotpotqa] [--cells m45,union]
"""
from __future__ import annotations

import sys

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from termrelay.eval.runner import EvalRunner  # noqa: E402
from termrelay.pool.channel_a import ChannelAPool  # noqa: E402
from termrelay.pool.hybrid_depth import HybridDepthPool  # noqa: E402
from termrelay.query.expansion import Bare, NewOnly  # noqa: E402

SEEDS = (42, 43, 44)
ALL_CELLS = ("lemma", "pure_sparse", "m45", "m45_qexp", "union",
             "union_qexp", "h50", "h100")
HOTPOT_CELLS = ALL_CELLS
XDATA_CELLS = ("lemma", "pure_sparse", "m45", "m45_qexp", "union",
               "union_qexp")

REF_ALL10 = {  # termrelay.tex Table 2（仅对照；逐种子锚见 ANCHORS.md）
    "hotpotqa": {"lemma": 51.0, "pure_sparse": 64.3, "m45": 79.5,
                 "m45_qexp": 80.3, "union": 85.9, "union_qexp": 87.4,
                 "h50": 77.6, "h100": 81.2},
    "2wiki": {"lemma": 24.3, "pure_sparse": 47.6, "m45": 50.3,
              "m45_qexp": 57.6, "union": 46.9, "union_qexp": 58.0},
    "musique": {"lemma": 6.8, "pure_sparse": 18.8, "m45": 29.8,
                "m45_qexp": 31.1, "union": 33.0, "union_qexp": 35.4},
}


def sparse_pool(words, sparse, depth):
    return [r.passage_id for r in sparse.retrieve(words, top_k=depth)]


def run_dataset(ds: str, cells) -> None:
    runner = EvalRunner(ds)
    runner.encode_queries()
    qids = [q.qid for q in runner.queries]
    results = {c: {"a10": [], "a5": []} for c in cells}

    # lemma 基线（seed 无关）
    if "lemma" in cells:
        ranked = {q.qid: sparse_pool(q.lemmas, runner.sparse, 10)
                  for q in runner.queries}
        h10, h5 = runner.hit_arrays(ranked, qids)
        results["lemma"]["a10"].append(float(h10.mean()) * 100)
        results["lemma"]["a5"].append(float(h5.mean()) * 100)
        print(f"  lemma: All@10 {h10.mean()*100:.1f} / All@5 {h5.mean()*100:.1f}")

    pool_s = ChannelAPool(runner.sparse, tier="s")
    pool_d = ChannelAPool(runner.sparse, tier="d")
    hybrid = HybridDepthPool()
    bare, newonly = Bare(), NewOnly()

    for seed in SEEDS:
        scorer, ep = runner.load_scorer(seed)
        print(f"  --- s{seed}/ep{ep} ---")
        # 逐 query 选词一次，各格复用（同一组五词）
        terms_by_q, r1_by_q = {}, {}
        for q in runner.queries:
            r1 = runner.round1_builder.build(q)
            r1_by_q[q.qid] = r1
            terms_by_q[q.qid] = scorer.select(q, r1, k=5)

        if "pure_sparse" in cells:
            ranked = {qid: sparse_pool(sorted(r1_by_q[qid].seeds)
                                       + terms_by_q[qid], runner.sparse, 10)
                      for qid in qids}
            h10, h5 = runner.hit_arrays(ranked, qids)
            results["pure_sparse"]["a10"].append(float(h10.mean()) * 100)
            results["pure_sparse"]["a5"].append(float(h5.mean()) * 100)

        grid = []
        if "m45" in cells:
            grid.append(("m45", pool_s, bare))
        if "m45_qexp" in cells:
            grid.append(("m45_qexp", pool_s, newonly))
        if "union" in cells:
            grid.append(("union", pool_d, bare))
        if "union_qexp" in cells:
            grid.append(("union_qexp", pool_d, newonly))
        for name, pb, qb in grid:
            pools, qtexts = {}, {}
            for q in runner.queries:
                r1 = r1_by_q[q.qid]
                terms = terms_by_q[q.qid]
                pools[q.qid] = pb.build(q, r1, terms)
                qtexts[q.qid] = qb.build(q, terms, r1.seeds)
            ranked = runner.rerank(f"mt_{ds}_{name}_s{seed}", pools, qtexts)
            h10, h5 = runner.hit_arrays(ranked, qids)
            results[name]["a10"].append(float(h10.mean()) * 100)
            results[name]["a5"].append(float(h5.mean()) * 100)

        if "h50" in cells or "h100" in cells:
            for k_, name in ((50, "h50"), (100, "h100")):
                if name not in cells:
                    continue
                from termrelay.retrieve.hybrid import Round1Builder
                rb = Round1Builder(sparse=runner.sparse, dense=runner.dense,
                                   sbert_model=runner._ensure_model(),
                                   k_dense=k_, k_sparse=k_)
                pools = {q.qid: hybrid.build(q, rb.build(q), [])
                         for q in runner.queries}
                qtexts = {q.qid: q.text for q in runner.queries}
                ranked = runner.rerank(f"mt_{ds}_{name}_s{seed}", pools,
                                       qtexts)
                h10, h5 = runner.hit_arrays(ranked, qids)
                results[name]["a10"].append(float(h10.mean()) * 100)
                results[name]["a5"].append(float(h5.mean()) * 100)

    print(f"\n  [{ds}] 汇总（3 种子 mean±std；参考锚见 REF）：")
    for c in cells:
        if not results[c]["a10"]:
            continue
        a10 = np.array(results[c]["a10"])
        a5 = np.array(results[c]["a5"])
        ref = REF_ALL10[ds].get(c)
        print(f"    {c:<12s} All@10 {a10.mean():.1f}±{a10.std():.1f}"
              f" / All@5 {a5.mean():.1f}±{a5.std():.1f}"
              + (f"   （参考 {ref}）" if ref is not None else ""))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="hotpotqa,2wiki,musique")
    ap.add_argument("--cells", default="")
    args = ap.parse_args()
    for ds in args.datasets.split(","):
        cells = tuple(args.cells.split(",")) if args.cells else \
            (HOTPOT_CELLS if ds == "hotpotqa" else XDATA_CELLS)
        print("=" * 90)
        print(f"  [{ds}] 主表")
        print("=" * 90)
        run_dataset(ds, cells)
    return 0


if __name__ == "__main__":
    sys.exit(main())
