"""批次 A-2 验收：eval/runner.py 复跑 step 3 锚点。

锚（逐种子 s42）：hotpotqa p77 → 87.7 / 2wiki exp50 → 57.8 / musique exp50 → 35.7。

三阶段：
1. 快检（无 BGE）：选点规则 / NormConstants / gold 口径抽查；并用 step 3
   验收留下的 rerank 缓存过 runner 的指标层——三集 All@10 必须复现锚值。
2. 选池一致性（无 BGE）：runner 全程选词组池，断言缓存排名 ⊆ 新池
   （池若不同，旧排名的 pid 必落出新池），报池规模。
3. 全量重跑（--rerank，需 BGE 服务）：runner 专属缓存键从零 rerank，
   端到端复现锚值。默认不跑（缓存复用已覆盖同一输入）。

用法：
    D:/conda_envs/wqrag/python.exe scripts/verify_runner_step3.py
    D:/conda_envs/wqrag/python.exe scripts/verify_runner_step3.py --rerank
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from termrelay.eval.runner import DATASETS, EvalRunner  # noqa: E402
from termrelay.pool.channel_a import ChannelAPool  # noqa: E402
from termrelay.query.expansion import NewOnly  # noqa: E402

STEP3_CACHE = ROOT / "outputs" / ".cache_step3"
ANCHORS_S42 = {"hotpotqa": 87.7, "2wiki": 57.8, "musique": 35.7}
EPOCHS_S42 = {"hotpotqa": 5, "2wiki": 8, "musique": 7}
C_SP = {"hotpotqa": 2.740578,
        "2wiki": 2.8503166163685094,     # split.json calibration 全精度
        "musique": 2.6923176666465443}
STEP3_TAGS = {"hotpotqa": "step3_newonly_union_hotpotqa_p77_s42",
              "2wiki": "step3_newonly_union_2wiki_s42",
              "musique": "step3_newonly_union_musique_s42"}


def check_dataset(ds: str, rerank: bool, fast: bool = False) -> bool:
    print("=" * 90)
    print(f"  [{ds}] runner 验收")
    print("=" * 90)
    runner = EvalRunner(ds)

    # ---- 阶段 1a：选点 / 常数 / gold 快检 ----
    ep = runner.epoch_of(42)
    norm = runner.norm_of()
    ok_ep = ep == EPOCHS_S42[ds]
    ok_csp = abs(norm.c_sp - C_SP[ds]) < 1e-6
    print(f"  选点 s42 → ep{ep}（期望 ep{EPOCHS_S42[ds]}）"
          f"{'✓' if ok_ep else '✗'}")
    print(f"  c_sp = {norm.c_sp:.6g}（期望 {C_SP[ds]:.6g}）"
          f"{'✓' if ok_csp else '✗'}")
    qids = [q.qid for q in runner.queries]
    g0 = runner.gold_of(qids[0])
    assert g0, f"gold 为空 qid={qids[0]}"
    print(f"  n_queries = {len(qids)}，gold 抽样 qid={qids[0][:24]}… "
          f"→ {len(g0)} 靶")

    # ---- 阶段 1b：指标层对 step 3 存量 rerank 缓存复算 ----
    ck = STEP3_CACHE / f"{STEP3_TAGS[ds]}_k10.pkl"
    with open(ck, "rb") as f:
        ranked = pickle.load(f)
    h10, h5 = runner.hit_arrays(ranked, qids)
    a10 = float(h10.mean()) * 100.0
    a5 = float(h5.mean()) * 100.0
    anchor = ANCHORS_S42[ds]
    ok_anchor = abs(a10 - anchor) <= 0.05
    print(f"  {runner.lineage(42, ep)} → All@10 {a10:.1f} / All@5 {a5:.1f}"
          f"（锚 {anchor}）{'✓' if ok_anchor else '✗'}")

    # ---- 阶段 2：选池一致性（缓存排名 ⊆ runner 新池）----
    ok_pool = True
    pools, qtexts = None, None
    if not fast:
        scorer, ep2 = runner.load_scorer(42)
        pools, qtexts = runner.run_selection(
            selector=scorer,
            pool_builder=ChannelAPool(runner.sparse, tier="d"),
            query_builder=NewOnly(), desc=f"W1+union {ds} s42")
        bad = 0
        for qid in qids:
            if not set(ranked.get(qid, [])) <= set(pools[qid]):
                bad += 1
        sizes = np.array([len(pools[q]) for q in qids], dtype=np.float64)
        ok_pool = bad == 0
        print(f"  池规模 mean {sizes.mean():.1f}（min {sizes.min()} / "
              f"max {sizes.max()}）；缓存排名 ⊆ 新池："
              f"{len(qids) - bad}/{len(qids)}"
              f"{'✓' if ok_pool else '✗ 不一致 ' + str(bad) + ' 条'}")
    else:
        print("  阶段 2 跳过（--fast）")

    # ---- 阶段 3（可选）：runner 专属缓存键全量 rerank ----
    ok_rerank = True
    if rerank:
        if pools is None:
            scorer, ep2 = runner.load_scorer(42)
            pools, qtexts = runner.run_selection(
                selector=scorer,
                pool_builder=ChannelAPool(runner.sparse, tier="d"),
                query_builder=NewOnly(), desc=f"W1+union {ds} s42")
        ranked2 = runner.rerank(f"runner_step3_{ds}_s42", pools, qtexts)
        h10b, _ = runner.hit_arrays(ranked2, qids)
        b = float(h10b.mean()) * 100.0
        ok_rerank = abs(b - anchor) <= 0.1
        print(f"  全量重跑：All@10 {b:.1f}（锚 {anchor}）"
              f"{'✓' if ok_rerank else '✗'}")

    ok = ok_ep and ok_csp and ok_anchor and ok_pool and ok_rerank
    print(f"  [{ds}] {'✓ PASS' if ok else '⚠ FAIL'}")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rerank", action="store_true",
                    help="阶段 3：runner 专属缓存键全量重跑（需 BGE 服务）")
    ap.add_argument("--fast", action="store_true",
                    help="跳过阶段 2 选池一致性（只跑阶段 1 快检）")
    ap.add_argument("--datasets", default="hotpotqa,2wiki,musique")
    args = ap.parse_args()
    results = {ds: check_dataset(ds, args.rerank, args.fast)
               for ds in args.datasets.split(",")}
    print("\n" + "=" * 90)
    print("  总结：" + " | ".join(f"{ds} {'PASS' if ok else 'FAIL'}"
                                  for ds, ok in results.items()))
    print("=" * 90)
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
