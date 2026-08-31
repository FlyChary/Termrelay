"""exp83 续 —— 非种子选词配额 5 vs 10：全管线 A/B（musique 全量 dev，
tier_d 池 + NewOnly qexp + BGE rerank，单种子 s42）。

与 exp83_quota10_ab.py（纯 sparse 检索，Δ=+1.7）的区别：两臂走完整锚点
链 —— Round1(50/50) → scorer.select(k) → Pool P_D（tier_d）→ qexp
NewOnly → BGE rerank（chunk 64）→ All@10 / All@5。

k=5 臂 = step 3 锚点配置本身（musique s42/ep7 全量 dev All@10 = 35.7，
reports/exp59_fulldev_union_qexp.md:59），先自检 ±0.2，过了 Δ 才可解读。
terms5 = terms10[:5]（同一 argsort 前缀），逐 query 选词只算一遍。

需 BGE reranker HTTP 服务在跑。musique 单种子：选词一遍 + 两臂 rerank
各一遍（缓存 outputs/.cache_runner/exp83f_*）。

用法（wqrag conda 环境）：
    D:/conda_envs/wqrag/python.exe scripts/exp83_quota10_full.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from termrelay.eval.runner import EvalRunner, pct  # noqa: E402
from termrelay.pool.channel_a import ChannelAPool  # noqa: E402
from termrelay.query.expansion import NewOnly  # noqa: E402

REPORT = ROOT / "reports" / "exp83_quota10_full.md"
ANCHOR_K5 = 35.7           # step 3 锚点（musique s42/ep7 全量 dev）
TOL_ANCHOR = 0.2
L: list = []


def p(*a) -> None:
    line = " ".join(str(x) for x in a)
    print(line, flush=True)
    L.append(line)


def run_seed(runner: EvalRunner, seed: int) -> dict:
    scorer, ep = runner.load_scorer(seed)
    pool_d = ChannelAPool(runner.sparse, tier="d")
    newonly = NewOnly()

    pools5, pools10, qt5, qt10 = {}, {}, {}, {}
    for q in tqdm(runner.queries, desc=f"select s{seed}", mininterval=1.0):
        r1 = runner.round1_builder.build(q)
        terms10 = scorer.select(q, r1, k=10)
        terms5 = terms10[:5]
        pools5[q.qid] = pool_d.build(q, r1, terms5)
        pools10[q.qid] = pool_d.build(q, r1, terms10)
        qt5[q.qid] = newonly.build(q, terms5, r1.seeds)
        qt10[q.qid] = newonly.build(q, terms10, r1.seeds)

    ranked5 = runner.rerank(f"exp83f_q5_{runner.dataset}_s{seed}",
                            pools5, qt5, top_k=10)
    ranked10 = runner.rerank(f"exp83f_q10_{runner.dataset}_s{seed}",
                             pools10, qt10, top_k=10)
    h10_5, h5_5 = runner.hit_arrays(ranked5)
    h10_10, h5_10 = runner.hit_arrays(ranked10)

    n_pool_diff = sum(1 for q in runner.queries
                      if pools5[q.qid] != pools10[q.qid])
    n_top10_diff = sum(1 for q in runner.queries
                       if ranked5[q.qid] != ranked10[q.qid])
    both = int(((h10_5 == 1) & (h10_10 == 1)).sum())
    up = int(((h10_5 == 0) & (h10_10 == 1)).sum())
    down = int(((h10_5 == 1) & (h10_10 == 0)).sum())
    neither = int(((h10_5 == 0) & (h10_10 == 0)).sum())

    res = {
        "seed": seed, "ep": ep,
        "a10_5": pct(h10_5.sum(), len(h10_5)),
        "a5_5": pct(h5_5.sum(), len(h5_5)),
        "a10_10": pct(h10_10.sum(), len(h10_10)),
        "a5_10": pct(h5_10.sum(), len(h5_10)),
        "n_pool_diff": n_pool_diff,
        "n_top10_diff": n_top10_diff,
        "both": both, "up": up, "down": down, "neither": neither,
        "avg_pool5": float(np.mean([len(v) for v in pools5.values()])),
        "avg_pool10": float(np.mean([len(v) for v in pools10.values()])),
    }
    n = len(runner.queries)
    p(f"\n  --- s{seed}/ep{ep}（{n} 条，全管线 tier_d + NewOnly + BGE）---")
    p(f"  池: 均值 {res['avg_pool5']:.0f} → {res['avg_pool10']:.0f} 页；"
      f"池内容变化 {res['n_pool_diff']}/{n} 条")
    p(f"  k=5 : All@10 = {res['a10_5']:.1f}   All@5 = {res['a5_5']:.1f}")
    p(f"  k=10: All@10 = {res['a10_10']:.1f}   All@5 = {res['a5_10']:.1f}")
    p(f"  Δ(All@10) = {res['a10_10'] - res['a10_5']:+.1f}"
      f"   Δ(All@5) = {res['a5_10'] - res['a5_5']:+.1f}")
    p(f"  rerank top-10 变化 {res['n_top10_diff']}/{n} 条")
    p(f"  All@10 逐 query: 双中 {both} / k5 漏 k10 中 {up} / "
      f"k5 中 k10 漏 {down} / 双漏 {neither}")
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="42",
                    help="逗号分隔；默认只跑 42（锚点自检种子）")
    args = ap.parse_args()
    seeds = tuple(int(s) for s in args.seeds.split(","))

    p("=" * 90)
    p("  exp83 续 —— 非种子选词配额 5 vs 10：全管线（musique 全量 dev，"
      "tier_d + NewOnly + BGE）")
    p("=" * 90)
    runner = EvalRunner("musique")
    runner.encode_queries()
    results = [run_seed(runner, s) for s in seeds]

    p("\n" + "=" * 90)
    p("  汇总")
    p("=" * 90)
    for r in results:
        p(f"  s{r['seed']}/ep{r['ep']}:  "
          f"k5 All@10={r['a10_5']:.1f}  k10 All@10={r['a10_10']:.1f}  "
          f"Δ={r['a10_10'] - r['a10_5']:+.1f}   "
          f"(All@5: {r['a5_5']:.1f} → {r['a5_10']:.1f})")
    s42 = next((r for r in results if r["seed"] == 42), None)
    if s42 is not None:
        ok = abs(s42["a10_5"] - ANCHOR_K5) <= TOL_ANCHOR
        p(f"\n  自检：k5 臂 = step3 锚点配置，s42 All@10 = {s42['a10_5']:.1f}"
          f"（锚 {ANCHOR_K5}，±{TOL_ANCHOR}）→ "
          f"{'✓ PASS（管线复现成立，Δ 可解读）' if ok else '✗ FAIL（先查管线，Δ 不可信）'}")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    p(f"\n  报告 → {REPORT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
