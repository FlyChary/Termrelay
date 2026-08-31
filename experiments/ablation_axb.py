"""Table 4：A×B 消融（含 page-matched 对照）。薄脚本，只做配置组合。

迁自 diag_exp78_page_matched_interaction.py（page-matched 版 A-off）。

四格（All@10）：
  00 = A off（page-matched RRF-n_q 池）× B off（bare query）
  01 = A off × B on（qexp newonly，与 11 同组五词）
  10 = A on（P_D = σ50 ∪ h50）× B off
  11 = A on × B on
交互 I = y11 − y10 − y01 + y00，逐 run（逐 seed）计算再平均（不从四格
SD 传播）；CI = eval/stats.paired_bootstrap（2,000 次、query 级配对重抽、
95% percentile）。

默认从 exp78 存量四格 rerank 缓存读（纯统计、逐位可复现）——第五步验收
只迁不跑全量；如需新框架重算，走 runner + PageMatchedPool/ChannelAPool
组装（缓存键 axb_{ds}_{cell}_s{seed}），此处留接口不实现。

锚：hotpotqa I = 0.9±0.1 / 2wiki I = 8.7±0.1 / musique I = 1.4±0.2。
报锚谱系：
  hotpotqa warmstart_prf_p77 s{42,43,44}/ep{5,3,2} c_sp=2.740578
  2wiki    warmstart_exp50_2wiki s{42,43,44}/ep{8,1,5} c_sp=split.json
  musique  warmstart_exp50_musique s{42,43,44}/ep{7,5,8} c_sp=split.json

用法：python experiments/ablation_axb.py [--datasets 2wiki]
"""
from __future__ import annotations

import sys

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from termrelay.eval.runner import WQ, EvalRunner  # noqa: E402
from termrelay.eval.stats import (CELLS, interaction_summary,  # noqa: E402
                                  paired_bootstrap)

SEEDS = (42, 43, 44)
ANCHOR_I = {"hotpotqa": (0.9, 0.1), "2wiki": (8.7, 0.1), "musique": (1.4, 0.2)}
# termrelay.tex Table 4（matched budget，三种子均值）
REF_CELLS = {"hotpotqa": (79.9, 80.6, 85.9, 87.4),
             "2wiki": (40.0, 42.4, 46.9, 58.0),
             "musique": (30.9, 32.0, 33.0, 35.4)}
# 未匹配对照（自然系统，不在论文表中）：h50 口径 A-off
REF_UNMATCHED = {"hotpotqa": (77.6, 78.1, 85.9, 87.4, 1.0),
                 "2wiki": (39.6, 41.7, 46.9, 58.0, 9.0),
                 "musique": (30.2, 30.9, 33.0, 35.4, 1.7)}
# 页数锚（query×seed 对）：2wiki 37728 / hotpot 2223 / musique 7251
# 两 B-on 格词集 mismatch = 0（结构性检查见 scripts/verify_page_matched.py）

# exp78 存量四格缓存（迁移期间只读复用）
OLD_CACHE = {
    "hotpotqa": WQ / "data" / "processed" / "pseudo_labels" / ".cache",
    "2wiki": WQ / "data" / "processed" / "2wiki" / ".cache",
    "musique": WQ / "data" / "processed" / "musique" / ".cache",
}


def old_tag(ds: str, cell: str, seed: int) -> str:
    if ds == "hotpotqa":
        return f"exp78_c{cell}_hotpot_p77_s{seed}_k10"
    return f"exp78_c{cell}_{ds}_s{seed}_k10"


def run_dataset(ds: str) -> dict:
    runner = EvalRunner(ds)
    qids = [q.qid for q in runner.queries]
    per_seed_hits = {}
    for seed in SEEDS:
        cols = []
        for cell in CELLS:
            ck = OLD_CACHE[ds] / f"{old_tag(ds, cell, seed)}.pkl"
            with open(ck, "rb") as f:
                ranked = pickle.load(f)
            h10, _ = runner.hit_arrays(ranked, qids)
            cols.append(h10)
        per_seed_hits[seed] = np.column_stack(cols)
        r = paired_bootstrap(per_seed_hits[seed])
        print(f"  s{seed}/ep{runner.epoch_of(seed)}: 四格 All@10 = "
              + " / ".join(f"{v:.1f}" for v in r["cells"])
              + f" | I = {r['I']:+.2f} | I CI [{r['I_ci'][0]:.1f}, "
              f"{r['I_ci'][1]:.1f}]")
    out = interaction_summary(per_seed_hits)
    anchor, tol = ANCHOR_I[ds]
    ok = abs(out["I_mean"] - anchor) <= tol
    ref = REF_CELLS[ds]
    print(f"  四格均值 = " + " / ".join(f"{v:.1f}" for v in
          [np.mean([h[:, c].mean() * 100 for h in per_seed_hits.values()])
           for c in range(4)]) + f"（论文表 {ref}）")
    print(f"  [{ds}] I = {out['I_mean']:.2f} ± {out['I_std']:.2f}"
          f"（锚 {anchor}±{tol}）{'✓' if ok else '✗'}")
    print(f"  ⚠ 交互逐 run 算再平均；从四格均值相减会差 0.1")
    print(f"  谱系：{runner.lineage(42, runner.epoch_of(42))}（三种子同族）")
    return {"ok": ok, **out}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="hotpotqa,2wiki,musique")
    args = ap.parse_args()
    results = {}
    for ds in args.datasets.split(","):
        print("=" * 90)
        print(f"  [{ds}] A×B 2×2（page-matched A-off）")
        print("=" * 90)
        results[ds] = run_dataset(ds)
    ok = all(r["ok"] for r in results.values())
    print("\n  总结：" + " | ".join(f"{ds} {'PASS' if r['ok'] else 'FAIL'}"
                                   for ds, r in results.items()))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
