"""exp81 补项：三方选词的互补上界（零重排，HotpotQA val 741，S/D 两档）。

对每条 query 取「gold 页是否被池完全覆盖」0/1 判定，报：
  1. 单方覆盖率：scorer / RM3 / CEQE
  2. 两两并集：scorer∪RM3、scorer∪CEQE、RM3∪CEQE（任一方覆盖到就算）
  3. 三方并集
  4. 三方交集（都覆盖到）
口径：并集是**覆盖判定**的并，不是把三方的词合起来重新扩池——后者是
另一个实验（需重跑）。这是 **oracle 上界**，不是可部署的量：实际部署
无法预知哪条 query 该用哪个 selector。只报数，不下结论。

数据来源：
  - RM3/CEQE 池覆盖 → reports/exp81_baselines_full.jsonl（已有）
  - scorer 池覆盖 → 重建（scorer s42 选词 + ChannelAPool 组池；
    纯稀疏检索，不涉及重排）
顺带：scorer 未覆盖而 RM3 独有覆盖的 query，现成字段特征扫描
（seeds 数、D 档是否仍独有、All@10），无明显模式即报"未见明显模式"。

用法：python scripts/exp81_oracle_union.py
输出：打印 + 追加 reports/exp81_baselines_full.md 的 HotpotQA 段
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import numpy as np  # noqa: E402

from termrelay.eval.runner import EvalRunner  # noqa: E402
from termrelay.pool.channel_a import ChannelAPool  # noqa: E402

JSONL = ROOT / "reports" / "exp81_baselines_full.jsonl"
REPORT = ROOT / "reports" / "exp81_baselines_full.md"
SCORER_SEED = 42

L: list = []


def p(*a) -> None:
    line = " ".join(str(x) for x in a)
    print(line, flush=True)
    L.append(line)


def cov_indicator(runner, pool_pids, qid) -> int:
    gold = set(runner.gold_of(qid))
    titles = {x.split(" | ")[0] for x in pool_pids}
    return int(gold <= titles)


def main() -> int:
    # ---- RM3/CEQE 覆盖（已有 JSONL）----
    cov = {}     # (selector, tier) -> {qid: 0/1}
    pools = {}   # (selector, tier) -> {qid: [pid]}
    hits10 = {}  # (selector, tier) -> {qid: all10}
    with open(JSONL, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec["dataset"] != "hotpotqa" or rec["selector"] not in \
                    ("rm3", "ceqe") or rec["channel_b"] != "off":
                continue
            key = (rec["selector"], rec["tier"])
            cov.setdefault(key, {})[rec["query_id"]] = rec["pool_coverage"]
            pools.setdefault(key, {})[rec["query_id"]] = rec["pool_page_ids"]
            hits10.setdefault(key, {})[rec["query_id"]] = rec["all10"]
    qids = sorted(cov[("rm3", "S")])
    assert len(qids) == 741, f"hotpotqa 行数 {len(qids)} ≠ 741"

    # ---- scorer 池覆盖（重建：选词 + 组池，无重排）----
    runner = EvalRunner("hotpotqa")
    runner.encode_queries()
    scorer, ep = runner.load_scorer(SCORER_SEED)
    pool_s = ChannelAPool(runner.sparse, tier="s")
    pool_d = ChannelAPool(runner.sparse, tier="d")
    seeds_n = {}
    for tier, pb in (("S", pool_s), ("D", pool_d)):
        cov[("scorer", tier)] = {}
        pools[("scorer", tier)] = {}
    for q in runner.queries:
        r1 = runner.round1_builder.build(q)
        seeds_n[q.qid] = len(r1.seeds)
        terms = scorer.select(q, r1, k=5)
        for tier, pb in (("S", pool_s), ("D", pool_d)):
            pool = pb.build(q, r1, terms)
            pools[("scorer", tier)][q.qid] = pool
            cov[("scorer", tier)][q.qid] = cov_indicator(runner, pool, q.qid)
    p(f"scorer 池覆盖重建完成（warmstart_prf_p77 s{SCORER_SEED}/ep{ep} "
      f"c_sp=2.740578，纯稀疏，无重排）")

    # ---- 1-4：单方 / 两两并集 / 三方并集 / 三方交集 ----
    p("")
    p("## 互补上界（oracle，HotpotQA val 741；覆盖 = gold 全在池内）")
    p("")
    p("⚠ oracle 上界 = 「能预知每条 query 该用哪个 selector」的理想值，")
    p("  非可部署量；并集是覆盖判定的并，不是合词重扩池。")
    p("")
    for tier in ("S", "D"):
        cs = {q: cov[("scorer", tier)][q] for q in qids}
        cr = {q: cov[("rm3", tier)][q] for q in qids}
        cc = {q: cov[("ceqe", tier)][q] for q in qids}

        def rate(mask):
            return sum(1 for q in qids if mask(q)) / len(qids) * 100.0

        single = {"scorer": rate(lambda q: cs[q]),
                  "RM3": rate(lambda q: cr[q]),
                  "CEQE": rate(lambda q: cc[q])}
        pair = {"scorer∪RM3": rate(lambda q: cs[q] or cr[q]),
                "scorer∪CEQE": rate(lambda q: cs[q] or cc[q]),
                "RM3∪CEQE": rate(lambda q: cr[q] or cc[q])}
        union3 = rate(lambda q: cs[q] or cr[q] or cc[q])
        inter3 = rate(lambda q: cs[q] and cr[q] and cc[q])
        p(f"### {tier} 档")
        p("| 覆盖方 | % |")
        p("|---|---|")
        for k, v in single.items():
            p(f"| {k}（单方） | {v:.1f} |")
        for k, v in pair.items():
            p(f"| {k}（两两并集） | {v:.1f} |")
        p(f"| scorer∪RM3∪CEQE（三方并集） | {union3:.1f} |")
        p(f"| scorer∩RM3∩CEQE（三方交集） | {inter3:.1f} |")
        p("")

    # ---- 5：RM3 独有覆盖 query 的特征扫描（S 档）----
    uniq_rm3 = [q for q in qids
                if cov[("rm3", "S")][q] and not cov[("scorer", "S")][q]]
    uniq_ceqe = [q for q in qids
                 if cov[("ceqe", "S")][q] and not cov[("scorer", "S")][q]]
    p("### RM3/CEQE 独有覆盖（S 档，scorer 未覆盖）特征扫描")
    p(f"RM3 独有 {len(uniq_rm3)} 条 / CEQE 独有 {len(uniq_ceqe)} 条")
    for name, uniq in (("RM3", uniq_rm3), ("CEQE", uniq_ceqe)):
        if not uniq:
            continue
        seeds_uniq = np.mean([seeds_n[q] for q in uniq])
        seeds_all = np.mean([seeds_n[q] for q in qids])
        still_d = sum(1 for q in uniq
                      if cov[(name.lower(), "D")][q]
                      and not cov[("scorer", "D")][q])
        hit10_uniq = np.mean([hits10[(name.lower(), "S")][q]
                              for q in uniq]) * 100
        hit10_all = np.mean([hits10[(name.lower(), "S")][q]
                             for q in qids]) * 100
        p(f"- {name} 独有 {len(uniq)} 条：seeds 数均值 {seeds_uniq:.2f}"
          f"（全量 {seeds_all:.2f}）；D 档仍独有 {still_d}/{len(uniq)}；"
          f"S 档 A-only All@10 {hit10_uniq:.1f}（全量 {hit10_all:.1f}）")
    p("（仅现成字段；若无明显模式即报「未见明显模式」）")

    # ---- 追加报告 ----
    with open(REPORT, "a", encoding="utf-8") as f:
        f.write("\n\n# 补项：三方选词互补上界（HotpotQA，零重排）\n")
        f.write("\n".join(L) + "\n")
    p(f"\n已追加 → {REPORT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
