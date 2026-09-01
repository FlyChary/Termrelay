"""exp90 目标构建单测（CPU，无需索引）：验证 _row_target 的 baseline 逐位
不变 + w1/w2 加权正确（Σ=1、seeds=0、支持集⊇baseline、权重排序、零抬升排除）。

用法：D:/conda_envs/wqrag/python.exe tests/test_exp90_targets.py
"""
from __future__ import annotations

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

from termrelay.train.dataset import MultiPositivePRFDataset  # noqa: E402


def _instance(spec: str, a_weights: dict) -> MultiPositivePRFDataset:
    """跳过 __init__（不装载索引/编码器），只挂 _row_target 用到的属性。"""
    o = object.__new__(MultiPositivePRFDataset)
    o.weight_spec = spec
    o.a_weights = a_weights
    return o


def row_target(spec: str, r: dict, cands: list, seeds: set,
               a_weights: dict) -> tuple:
    in_loss = np.ones(len(cands), dtype=np.float32)
    for i, w in enumerate(cands):
        if w in seeds:
            in_loss[i] = 0.0
    # 真实口径：a_weights = query_id → {term → info}（sidecar 结构）
    aw = {r["query_id"]: a_weights} if a_weights else {}
    o = _instance(spec, aw)
    return o._row_target(r, cands, in_loss)


def main() -> int:
    cands = ["a", "b", "c", "d", "e"]
    seeds = {"a"}
    # b = 贪心∩A∩bridge Δ100；c = A∩shared Δ50（非贪心）；
    # d = A∩self-fb Δ10（非贪心）；e = 非 A 非贪心；f 场景 = A Δ0。
    aw = {
        "b": {"type": "bridge", "best_delta": 100, "tier": "A"},
        "c": {"type": "shared", "best_delta": 50, "tier": "A"},
        "d": {"type": "self-fb", "best_delta": 10, "tier": "A"},
    }
    r = {"query_id": "q", "seed_keywords": ["a"], "addition_order": ["b"]}
    fails = []

    def check(name, cond):
        print(f"  {'✓' if cond else '✗ FAIL'} {name}")
        if not cond:
            fails.append(name)

    # ---- baseline：净加词均分（逐字旧行为）----
    tgt, npos, sig = row_target("baseline", r, cands, seeds, aw)
    check("baseline target == [0,1,0,0,0]",
          np.array_equal(tgt, np.array([0, 1.0, 0, 0, 0], dtype=np.float32)))
    check("baseline seed(a)=0", tgt[0] == 0.0)
    check("baseline has_signal True", sig is True)

    # ---- W1：type 权重 × 贪心1.5，行内归一化 ----
    tgt1, npos1, sig1 = row_target("w1", r, cands, seeds, aw)
    w_b, w_c, w_d = 3.3 * 1.5, 1.0, 1.0
    s1 = w_b + w_c + w_d
    check("w1 support == {b,c,d}",
          set(np.nonzero(tgt1)[0]) == {1, 2, 3})
    check("w1 seed(a)=0 & neg(e)=0", tgt1[0] == 0 and tgt1[4] == 0)
    check("w1 Σtarget == 1", abs(tgt1.sum() - 1.0) < 1e-5)
    check("w1 target[b] == 4.95/6.95", abs(tgt1[1] - w_b / s1) < 1e-5)
    check("w1 target[c] == 1/6.95", abs(tgt1[2] - w_c / s1) < 1e-5)
    check("w1 bridge(b) > shared(c)", tgt1[1] > tgt1[2])
    check("w1 支持集 ⊇ baseline 支持集",
          {1} <= set(np.nonzero(tgt1)[0]))

    # ---- W2：log1p(best_Δ)，行内归一化；按 Δ 排序 ----
    tgt2, npos2, sig2 = row_target("w2", r, cands, seeds, aw)
    wb, wc, wd = np.log1p(100), np.log1p(50), np.log1p(10)
    s2 = wb + wc + wd
    check("w2 support == {b,c,d}", set(np.nonzero(tgt2)[0]) == {1, 2, 3})
    check("w2 Σtarget == 1", abs(tgt2.sum() - 1.0) < 1e-5)
    check("w2 target[b] == log1p(100)/Σ", abs(tgt2[1] - wb / s2) < 1e-5)
    check("w2 按 Δ 降序 b>c>d", tgt2[1] > tgt2[2] > tgt2[3])
    check("w2 支持集 ⊇ baseline 支持集", {1} <= set(np.nonzero(tgt2)[0]))

    # ---- W2 零抬升排除：A 但 best_delta=0 → 权重 0 → 不在 target ----
    aw2 = dict(aw)
    aw2["e"] = {"type": "shared", "best_delta": 0, "tier": "A"}   # e: A Δ0
    tgt2e, _, _ = row_target("w2", r, cands, seeds, aw2)
    check("w2 A-Δ0(e) 权重0 → target[e]=0", tgt2e[4] == 0.0)

    # ---- sidecar 无该 query（回退 baseline）且无贪心 → 无信号，全 0 ----
    r_empty = {"query_id": "q0", "seed_keywords": ["a"], "addition_order": []}
    tgt0, npos0, sig0 = row_target("w1", r_empty, cands, seeds, {})
    check("无正例行（sidecar 缺+无贪心）→ 全 0 且 has_signal False",
          tgt0.sum() == 0.0 and npos0 == 0 and sig0 is False)

    # ---- baseline 不受 a_weights 影响（即使传了 w 数据）----
    tgt_base2, _, _ = row_target("baseline", r, cands, seeds, aw)
    check("baseline 逐位与 a_weights 无关",
          np.array_equal(tgt_base2, np.array([0, 1.0, 0, 0, 0],
                                             dtype=np.float32)))

    print(f"\n  {('全部 PASS ✓' if not fails else f'{len(fails)} 项 FAIL')}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
