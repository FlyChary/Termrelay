"""批次 A-1 验收：eval/stats.py paired bootstrap 复现 exp78 2Wiki 交互锚。

锚（用户给定）：I = 8.7±0.1（三种子 mean±std），逐种子 95% CI =
[8.1,9.2] / [8.1,9.2] / [8.2,9.3]。

输入 = exp78 的 2Wiki 存量四格 rerank 缓存（纯统计、无 GPU、无 BGE）：
  data/processed/2wiki/.cache/exp78_c{00,01,10,11}_2wiki_s{42,43,44}_k10.pkl
命中口径逐字同 diag_exp78 的 xdata 分支：gold = gold_pids→titles（去重保序），
title 级 All@10；query 顺序 = dev_queries.jsonl 文件序。

用法：D:/conda_envs/wqrag/python.exe scripts/verify_stats_bootstrap.py
"""
from __future__ import annotations

import json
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

from termrelay.eval.stats import (CELLS,  # noqa: E402
                                  interaction_summary)

WQ = ROOT                                  # 本地布局（原 wqrag 旧目录已退役）
DEV = WQ / "data" / "processed" / "2wiki" / "dev_queries.jsonl"
CORPUS = WQ / "data" / "processed" / "2wiki" / "corpus.jsonl"
CACHE = WQ / "data" / "processed" / "2wiki" / ".cache"
SEEDS = (42, 43, 44)
ANCHOR_I = (8.7, 0.1)
ANCHOR_CIS = {42: (8.1, 9.2), 43: (8.1, 9.2), 44: (8.2, 9.3)}


def main() -> int:
    pid2title = {}
    with open(CORPUS, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                e = json.loads(line)
                pid2title[e["pid"]] = e["title"]

    queries = []
    with open(DEV, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                queries.append(json.loads(line))
    qids = [q["query_id"] for q in queries]

    def gold_of(q):
        seen, out = set(), []
        for pid in q["gold_pids"]:
            t = pid2title.get(pid)
            if t is not None and t not in seen:
                seen.add(t)
                out.append(t)
        return out

    golds = {q["query_id"]: gold_of(q) for q in queries}

    def hit10(pids, gold):
        t = {pid2title.get(x) for x in pids[:10]}
        return int(all(g in t for g in gold))

    per_seed_hits = {}
    for seed in SEEDS:
        cols = []
        for cell in CELLS:
            ck = CACHE / f"exp78_c{cell}_2wiki_s{seed}_k10.pkl"
            with open(ck, "rb") as f:
                ranked = pickle.load(f)
            cols.append(np.array([hit10(ranked.get(q, []), golds[q])
                                  for q in qids], dtype=np.float64))
            miss = sum(1 for q in qids if q not in ranked)
            if miss:
                print(f"  ⚠ {ck.name} 缺 {miss} q")
        per_seed_hits[seed] = np.column_stack(cols)
        print(f"  s{seed}: n={len(qids)} 四格 All@10 = "
              + " / ".join(f"{v:.1f}"
                           for v in per_seed_hits[seed].mean(0) * 100.0))

    out = interaction_summary(per_seed_hits)
    print("\n  逐种子交互 I_s 与 95% CI（2000 次，rng seed 20260819）:")
    ok_ci = True
    for seed in SEEDS:
        r = out["per_seed"][seed]
        lo, hi = r["I_ci"]
        got = (round(lo, 1), round(hi, 1))
        exp = ANCHOR_CIS[seed]
        mark = "✓" if got == exp else "✗"
        ok_ci = ok_ci and (got == exp)
        print(f"    s{seed}: I_s = {r['I']:.2f}  CI [{lo:.1f}, {hi:.1f}]"
              f"  期望 {exp} {mark}")
    got_summary = (round(out["I_mean"], 1), round(out["I_std"], 1))
    ok_i = got_summary == ANCHOR_I
    print(f"\n  I = {out['I_mean']:.2f} ± {out['I_std']:.2f}"
          f"   期望 {ANCHOR_I[0]}±{ANCHOR_I[1]} "
          f"{'✓' if ok_i else '✗'}")
    ok = ok_ci and ok_i
    print(f"  {'✓ PASS：paired bootstrap 逐位复现 exp78 2Wiki 交互锚' if ok else '⚠ FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
