"""exp83 —— 非种子选词配额 5 → 10 的单变量 A/B（musique 全量 dev 2417）。

只看词表对 sparse 检索的直接影响，**不建池、不 rerank**（用户定案）：

    W1(k) = seeds 字母序 + 非种子 top-k（分数序）
    → sparse.retrieve(W1, top_k=10) → All@10 / All@5（gold pid 级）

两臂唯一差异 = 词表里的非种子词 5 个还是 10 个；round1/选词/检索同一
代码路径。k=10 的 terms 与 k=5 的 terms 来自同一 argsort（terms5 =
terms10[:5]），逐 query 选词只算一遍。

动机（exp74 诊断）：top-5 对候选表 bridge 词召回仅 20.6%，6-10 名里
bridge 浓度与 1-5 名相当（rank 中位 20）；加 5 个非种子词能否把 gold
页顶进 sparse top-10。

无锚点自检（此链路非 step 3 锚点链：无池无 rerank），k5 臂即 A/B 基线。
不需 BGE 服务、不需池；~几分钟。

用法（wqrag conda 环境）：
    D:/conda_envs/wqrag/python.exe scripts/exp83_quota10_ab.py
    D:/conda_envs/wqrag/python.exe scripts/exp83_quota10_ab.py --seeds 42,43,44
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

REPORT = ROOT / "reports" / "exp83_quota10_ab.md"
L: list = []


def p(*a) -> None:
    line = " ".join(str(x) for x in a)
    print(line, flush=True)
    L.append(line)


def run_seed(runner: EvalRunner, seed: int) -> dict:
    scorer, ep = runner.load_scorer(seed)
    sparse = runner.sparse

    r5, r10 = {}, {}       # qid → sparse top-10 (pid 序)
    n_terms_gt5 = 0        # 非种子候选 >5（k=10 才有增量的 query）
    n_terms_lt5 = 0        # 非种子候选 <5（两臂词表相同）
    n_terms10_len = []
    for q in tqdm(runner.queries, desc=f"select s{seed}", mininterval=1.0):
        r1 = runner.round1_builder.build(q)
        terms10 = scorer.select(q, r1, k=10)
        terms5 = terms10[:5]
        n_terms10_len.append(len(terms10))
        if len(terms10) > 5:
            n_terms_gt5 += 1
        elif len(terms10) < 5:
            n_terms_lt5 += 1
        w5 = sorted(r1.seeds) + terms5
        w10 = sorted(r1.seeds) + terms10
        r5[q.qid] = [x.passage_id for x in sparse.retrieve(w5, top_k=10)]
        r10[q.qid] = [x.passage_id for x in sparse.retrieve(w10, top_k=10)]

    h10_5, h5_5 = runner.hit_arrays(r5)
    h10_10, h5_10 = runner.hit_arrays(r10)

    n_diff = sum(1 for q in runner.queries if r5[q.qid] != r10[q.qid])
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
        "n_diff": n_diff,
        "both": both, "up": up, "down": down, "neither": neither,
        "avg_terms": float(np.mean(n_terms10_len)),
        "n_gt5": n_terms_gt5, "n_lt5": n_terms_lt5,
    }
    n = len(runner.queries)
    p(f"\n  --- s{seed}/ep{ep}（{n} 条）---")
    p(f"  非种子选词: 均值 {res['avg_terms']:.2f} 个"
      f"（>5 的 query {res['n_gt5']}/{n}，"
      f"<5 的 {res['n_lt5']}/{n}）")
    p(f"  k=5 : All@10 = {res['a10_5']:.1f}   All@5 = {res['a5_5']:.1f}")
    p(f"  k=10: All@10 = {res['a10_10']:.1f}   All@5 = {res['a5_10']:.1f}")
    p(f"  Δ(All@10) = {res['a10_10'] - res['a10_5']:+.1f}"
      f"   Δ(All@5) = {res['a5_10'] - res['a5_5']:+.1f}")
    p(f"  sparse top-10 排序变化 {res['n_diff']}/{n} 条")
    p(f"  All@10 逐 query: 双中 {both} / k5 漏 k10 中 {up} / "
      f"k5 中 k10 漏 {down} / 双漏 {neither}")
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="42",
                    help="逗号分隔；默认只跑 42，全量 --seeds 42,43,44")
    args = ap.parse_args()
    seeds = tuple(int(s) for s in args.seeds.split(","))

    p("=" * 90)
    p("  exp83 —— 非种子选词配额 5 vs 10（musique 全量 dev，"
      "仅 sparse 检索，无池无 rerank）")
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
    if len(results) > 1:
        d = np.array([r["a10_10"] - r["a10_5"] for r in results])
        p(f"  多种子 Δ(All@10) = {d.mean():+.1f} ± {d.std():.1f}"
          f"（逐种子: {', '.join(f'{x:+.1f}' for x in d)}）")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    p(f"\n  报告 → {REPORT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
