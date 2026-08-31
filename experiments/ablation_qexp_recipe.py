"""§6.3 查询扩展配方消融（Bare / NewOnly / Full / SeedsOnly）。薄脚本，只做配置组合。

迁自 diag_exp56_qexp_ablation.py（2wiki/musique 1000 分层子集）与
94_hotpotqa_qexp_newonly.py（hotpot 全量 741）的配方维。

格集：4 配方 × 2 池档（m45 / union），All@5 与 All@10：
  bare      = question
  full      = question + seeds + 非种子 top-5（无空词表回退）
  newonly   = question + 非种子 top-5（空则回退）
  seedsonly = question + seeds（空则回退）
人群：hotpot = val 741 全量（3 种子）；2wiki/musique = 分层子集 1000
（seed 42 按 type/n_hops 分层，与旧诊断同子集）。

参考锚（旧报告原数，仅对照；hotpot 为 p39 族旧值）：
  hotpot union newonly：@5 83.2±0.3 / @10 87.4±0.2
    （reports/exp56_hotpotqa_qexp_newonly.md:20）
  2wiki 1000 子集 s42（reports/exp56_qexp_ablation.md）：
    bare 49.8/48.0、full 54.8/56.4、newonly 57.2/59.0、seedsonly 47.3/45.9
    （m45/union All@10）

用法：python experiments/ablation_qexp_recipe.py [--datasets 2wiki]
"""
from __future__ import annotations

import sys

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import argparse
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from termrelay.eval.runner import EvalRunner  # noqa: E402
from termrelay.pool.channel_a import ChannelAPool  # noqa: E402
from termrelay.query.expansion import (Bare, Full,  # noqa: E402
                                       NewOnly, SeedsOnly)

VARIANTS = {"bare": Bare, "full": Full, "newonly": NewOnly,
            "seedsonly": SeedsOnly}
SEEDS_HOTPOT = (42, 43, 44)
SUBSET_N = 1000


def stratified_sample(queries, axis_of, n, seed=42):
    """按轴比例分层采样（逐字同 diag_exp56/79）。"""
    rng = random.Random(seed)
    groups = defaultdict(list)
    for q in queries:
        groups[axis_of(q)].append(q)
    total = len(queries)
    raw = {ax: n * len(g) / total for ax, g in groups.items()}
    alloc = {ax: int(v) for ax, v in raw.items()}
    rem = n - sum(alloc.values())
    for ax, _ in sorted(raw.items(), key=lambda kv: (-(kv[1] % 1), kv[0]))[:rem]:
        alloc[ax] += 1
    picked = []
    for ax in sorted(groups):
        gg = list(groups[ax])
        rng.shuffle(gg)
        picked.extend(gg[:alloc[ax]])
    return picked


def axis_of(ds: str):
    if ds == "2wiki":
        return lambda e: e["type"]
    return lambda e: f"{e['n_hops']}hop"


def run_dataset(ds: str) -> None:
    runner = EvalRunner(ds)
    runner.encode_queries()
    if ds == "hotpotqa":
        seeds, subset = SEEDS_HOTPOT, None
    else:
        seeds = (42,)
        entries = [runner.entries[q.qid] for q in runner.queries]
        picked = stratified_sample(entries, axis_of(ds), SUBSET_N)
        subset = {e["query_id"] for e in picked}
    qids = [q.qid for q in runner.queries if subset is None
            or q.qid in subset]
    pool_s = ChannelAPool(runner.sparse, tier="s")
    pool_d = ChannelAPool(runner.sparse, tier="d")

    for seed in seeds:
        scorer, ep = runner.load_scorer(seed)
        print(f"  --- s{seed}/ep{ep} ---")
        terms_by_q, r1_by_q = {}, {}
        for q in runner.queries:
            if subset is not None and q.qid not in subset:
                continue
            r1 = runner.round1_builder.build(q)
            r1_by_q[q.qid] = r1
            terms_by_q[q.qid] = scorer.select(q, r1, k=5)
        qmap = {q.qid: q for q in runner.queries}
        for tier, pb in (("m45", pool_s), ("union", pool_d)):
            for vname, V in VARIANTS.items():
                vb = V()
                pools, qtexts = {}, {}
                for qid in qids:
                    q = qmap[qid]
                    r1, terms = r1_by_q[qid], terms_by_q[qid]
                    pools[qid] = pb.build(q, r1, terms)
                    qtexts[qid] = vb.build(q, terms, r1.seeds)
                ranked = runner.rerank(
                    f"qxr_{ds}_{tier}_{vname}_s{seed}", pools, qtexts)
                h10, h5 = runner.hit_arrays(ranked, qids)
                print(f"    [{tier}×{vname}] All@10 {h10.mean()*100:.1f}"
                      f" / All@5 {h5.mean()*100:.1f} (n={len(qids)})")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="hotpotqa,2wiki,musique")
    args = ap.parse_args()
    for ds in args.datasets.split(","):
        print("=" * 90)
        print(f"  [{ds}] qexp 配方消融（4 配方 × m45/union）")
        print("=" * 90)
        run_dataset(ds)
    return 0


if __name__ == "__main__":
    sys.exit(main())
