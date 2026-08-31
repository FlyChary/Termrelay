"""§7 干净常数实验。薄脚本，只做配置组合。

迁自 diag_exp77_step3_retrain.py / rederive / zeroshot / auc 的对照装配。
⚠ 诊断性，产物不进主表。

c_sp：2.72（741-val 标定，旧）→ 2.740578（5,998 train 标定，干净）。
切分互斥：5,998 优化 + c_sp 拟合 / 666 选点（seed-7）/ 741 评估。
HotpotQA 主表 5 格 × 新旧两臂（3 种子 mean±SD ddof=0）：
  新臂 = warmstart_prf_p77 + c_sp=2.740578（论文现行口径）
  旧臂 = warmstart_prf_p39 + c_sp=2.72（exp77 之前口径）

参考锚（reports/exp77_step3_core.md，All@10 新 vs 旧）：
  pure sparse 64.3±0.5 vs 64.1（Δ+0.3）
  m45         79.5±0.2 vs 79.3（Δ+0.2）
  union       85.9±0.2 vs 86.1（Δ−0.2）
  m45+qexp    80.3±0.3 vs 79.9（Δ+0.3）
  union+qexp  87.4±0.3 vs 87.4（Δ+0.0）
判据：12 格中 11 格 |Δ|≤0.3；唯一超 ±0.4 = pure-sparse All@5（+1.5，
双向翻转抖动 a=70/b=103）；AUC ±0.001；零样本迁移 ±0.2。

用法：python experiments/constants_clean.py [--arm new|old|both]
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

from termrelay.eval.runner import WQ, EvalRunner  # noqa: E402
from termrelay.pool.channel_a import ChannelAPool  # noqa: E402
from termrelay.query.expansion import Bare, NewOnly  # noqa: E402
from termrelay.select.features import NormConstants  # noqa: E402

SEEDS = (42, 43, 44)
CELLS = ("pure_sparse", "m45", "union", "m45_qexp", "union_qexp")
REF = {  # exp77_step3_core.md：新 mean±SD / 旧值 / Δ
    "pure_sparse": ("64.3±0.5", "64.1", "+0.3"),
    "m45": ("79.5±0.2", "79.3", "+0.2"),
    "union": ("85.9±0.2", "86.1", "-0.2"),
    "m45_qexp": ("80.3±0.3", "79.9", "+0.3"),
    "union_qexp": ("87.4±0.3", "87.4", "+0.0"),
}


def sparse_pool(words, sparse, depth=10):
    return [r.passage_id for r in sparse.retrieve(words, top_k=depth)]


def run_arm(arm: str) -> dict:
    runner = EvalRunner("hotpotqa")
    runner.encode_queries()
    qids = [q.qid for q in runner.queries]
    if arm == "old":
        # exp77 之前口径：p39 ckpt + 模块默认常数（2.72）
        runner.spec = dict(runner.spec)
        runner.spec["ckpt_root"] = WQ / "checkpoints" / "warmstart_prf_p39"
        runner.spec["metrics_dir"] = WQ / "logs" / "warmstart_prf_p39"
        runner.spec["norm"] = NormConstants()   # 2.72（741-val 标定旧值）
    pool_s = ChannelAPool(runner.sparse, tier="s")
    pool_d = ChannelAPool(runner.sparse, tier="d")
    bare, newonly = Bare(), NewOnly()
    res = {c: [] for c in CELLS}
    for seed in SEEDS:
        scorer, ep = runner.load_scorer(seed)
        terms_by_q, r1_by_q = {}, {}
        for q in runner.queries:
            r1 = runner.round1_builder.build(q)
            r1_by_q[q.qid] = r1
            terms_by_q[q.qid] = scorer.select(q, r1, k=5)
        ranked_ps = {qid: sparse_pool(sorted(r1_by_q[qid].seeds)
                                      + terms_by_q[qid], runner.sparse)
                     for qid in qids}
        h10, _ = runner.hit_arrays(ranked_ps, qids)
        res["pure_sparse"].append(float(h10.mean()) * 100)
        for name, pb, qb in (("m45", pool_s, bare),
                             ("m45_qexp", pool_s, newonly),
                             ("union", pool_d, bare),
                             ("union_qexp", pool_d, newonly)):
            pools, qtexts = {}, {}
            for q in runner.queries:
                r1, terms = r1_by_q[q.qid], terms_by_q[q.qid]
                pools[q.qid] = pb.build(q, r1, terms)
                qtexts[q.qid] = qb.build(q, terms, r1.seeds)
            ranked = runner.rerank(f"cc_{arm}_{name}_s{seed}", pools, qtexts)
            h10, _ = runner.hit_arrays(ranked, qids)
            res[name].append(float(h10.mean()) * 100)
        print(f"  [{arm}] s{seed}/ep{ep} done")
    return {c: (float(np.mean(v)), float(np.std(v))) for c, v in res.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("new", "old", "both"), default="both")
    args = ap.parse_args()
    print("  c_sp：2.72（741-val，旧）→ 2.740578（5,998 train，干净）")
    print("  切分互斥：5,998 优化+拟合 / 666 选点 / 741 评估")
    arms = ("new", "old") if args.arm == "both" else (args.arm,)
    out = {}
    for arm in arms:
        print("=" * 90)
        print(f"  [{arm} 臂] HotpotQA 5 格（3 种子）")
        print("=" * 90)
        out[arm] = run_arm(arm)
        for c in CELLS:
            m, s = out[arm][c]
            print(f"    {c:<12s} All@10 {m:.1f}±{s:.1f}")
    if args.arm == "both":
        print("\n  Δ 表（新 − 旧，逐种子未舍入值相减后平均）：")
        for c in CELLS:
            print(f"    {c:<12s} Δ {out['new'][c][0] - out['old'][c][0]:+.1f}"
                  f"   （参考 {REF[c][2]}）")
        print("  判据：12 格中 11 格 |Δ|≤0.3；唯一例外 pure-sparse All@5 "
              "+1.5（双向翻转抖动）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
