"""§6.1 溯源：bridge / self-feedback 对照。薄脚本，只做配置组合。

迁自 diag_exp72_bridge_vs_selffeedback.py（2Wiki，单种子 s42，1000 分层
子集；gold 反事实——机制诊断，非可部署）。⚠ 诊断性，产物不进主表。

词分类（top-5 非种子选词逐词判定）：
  gold_split：gold titles 按是否在 round-1 titles 内分 G_in / G_out；
    sig_in  = G_in 各页签名并；sig_out = G_out 各页签名并；
    sig_ngr = round-1 中非 gold 页签名并；
    stratum = all（无 G_out）/ partial / none（无 G_in）/ empty
  classify(w)：
    w ∉ sig_in∪sig_out        → evidence-only
    w ∈ sig_ngr               → shared
    w ∈ sig_out               → bridge（指向池外 gold 页）
    其余（仅 sig_in）          → self-feedback

剔除实验（无回填）：A = 只剔 self-feedback；B = 只剔 bridge；
W1 = seeds + 剩余词 → m45/union 镜像池 → newonly rerank → ΔAll@10。

参考锚（termrelay.tex §6.1/§7，逐字见 ANCHORS.md）：
  top-5 构成（均值词数/5）：bridge 0.5 / self-feedback 1.9
    （分布 0:677 / 1:185 / 2:113 / 3:21 / 4:3 / 5:1）
  剔 bridge（1.7 词/query）：−20.2（浅）/ −20.3（深）
  剔 self-feedback（17.5 词/query）：−3.3 / −5.2；每词影响比 ≈60×
  MuSiQue：87% bridge 词来自第一跳 gold 页（该页仅 1% 未检索到）
  反事实替换：改善:变差 ≈15:1；oracle 上界 +12.5（浅）/ +10.4（深）

用法：python experiments/provenance_bridge.py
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

from termrelay.eval.metrics import page_title  # noqa: E402
from termrelay.eval.runner import EvalRunner  # noqa: E402
from termrelay.query.expansion import NewOnly  # noqa: E402

CLASSES = ("bridge", "self-feedback", "shared", "evidence-only")
SUBSET_N = 1000


def stratified_sample(entries, axis_of, n, seed=42):
    rng = random.Random(seed)
    groups = defaultdict(list)
    for e in entries:
        groups[axis_of(e)].append(e)
    total = len(entries)
    raw = {ax: n * len(g) / total for ax, g in groups.items()}
    alloc = {ax: int(v) for ax, v in raw.items()}
    rem = n - sum(alloc.values())
    for ax, _ in sorted(raw.items(),
                        key=lambda kv: (-(kv[1] % 1), kv[0]))[:rem]:
        alloc[ax] += 1
    picked = []
    for ax in sorted(groups):
        gg = list(groups[ax])
        rng.shuffle(gg)
        picked.extend(gg[:alloc[ax]])
    return picked


def dedup(pids):
    out, seen = [], set()
    for x in pids:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    runner = EvalRunner("2wiki")
    runner.encode_queries()
    entries = [runner.entries[q.qid] for q in runner.queries]
    picked = stratified_sample(entries, lambda e: e["type"], SUBSET_N)
    qset = {e["query_id"] for e in picked}
    qmap = {q.qid: q for q in runner.queries if q.qid in qset}
    qids = [e["query_id"] for e in picked]
    print(f"  2wiki s{args.seed}，1000 分层子集（type 轴，seed 42）")

    # title → 签名并（title2sig）
    title2sig: dict = {}
    for pid, kws in runner.page_keywords.items():
        title2sig.setdefault(page_title(pid), set()).update(k for k, _ in kws)

    scorer, ep = runner.load_scorer(args.seed)
    print(f"  谱系：{runner.lineage(args.seed, ep)}")
    newonly = NewOnly()

    records = []
    for qid in qids:
        q = qmap[qid]
        r1 = runner.round1_builder.build(q)
        terms = scorer.select(q, r1, k=5)
        gt = set(runner.gold_of(qid))
        r1_titles = {page_title(pid) for pid in r1.pages}
        G_in, G_out = gt & r1_titles, gt - r1_titles
        sig_in = set().union(*[title2sig.get(g, set()) for g in G_in]) \
            if G_in else set()
        sig_out = set().union(*[title2sig.get(g, set()) for g in G_out]) \
            if G_out else set()
        sig_ngr = set()
        for pid in r1.pages:
            if page_title(pid) not in gt:
                sig_ngr |= {k for k, _ in runner.page_keywords.get(pid, [])}
        sig_gold = sig_in | sig_out
        classes = []
        for w in terms:
            if w not in sig_gold:
                classes.append("evidence-only")
            elif w in sig_ngr:
                classes.append("shared")
            elif w in sig_out:
                classes.append("bridge")
            else:
                classes.append("self-feedback")
        n_in, n_out = len(G_in), len(G_out)
        stratum = ("all" if n_out == 0 and n_in > 0 else
                   "partial" if n_in > 0 and n_out > 0 else
                   "none" if n_in == 0 and n_out > 0 else "empty")
        records.append({"qid": qid, "q": q, "r1": r1, "terms": terms,
                        "classes": classes, "stratum": stratum})

    print("\n  项1 top-5 构成（均值词数/5）：")
    for k in CLASSES:
        mean = sum(r["classes"].count(k) for r in records) / len(records)
        print(f"    {k:<14s} {mean:.2f}")
    dist = [r["classes"].count("bridge") for r in records]
    print("    bridge 分布(0-5): " +
          " / ".join(f"{i}:{dist.count(i)}" for i in range(6)))

    # 剔除实验 A/B（无回填；gold 反事实，非可部署）
    base_ranked = {}
    pools_base, qtexts_base = {}, {}
    for r in records:
        rank = [x.passage_id for x in runner.sparse.retrieve(
            sorted(r["r1"].seeds) + r["terms"], top_k=100)]
        h5 = dedup([pid for pid, _ in r["r1"].dense_scores[:5]]
                   + [pid for pid, _ in r["r1"].sparse_scores[:5]])
        h50 = dedup([pid for pid, _ in r["r1"].dense_scores[:50]]
                    + [pid for pid, _ in r["r1"].sparse_scores[:50]])
        pools_base[(r["qid"], "m45")] = dedup(rank[:45] + h5)
        pools_base[(r["qid"], "union")] = dedup(h50 + rank[:50])
        qtexts_base[r["qid"]] = newonly.build(r["q"], r["terms"],
                                              r["r1"].seeds)

    def eval_variant(tag, keep_fn):
        pools, qtexts = {}, {}
        n_removed = []
        for r in records:
            kept = [w for w, cls in zip(r["terms"], r["classes"])
                    if keep_fn(cls)]
            n_removed.append(len(r["terms"]) - len(kept))
            rank = [x.passage_id for x in runner.sparse.retrieve(
                sorted(r["r1"].seeds) + kept, top_k=100)]
            h5 = dedup([pid for pid, _ in r["r1"].dense_scores[:5]]
                       + [pid for pid, _ in r["r1"].sparse_scores[:5]])
            h50 = dedup([pid for pid, _ in r["r1"].dense_scores[:50]]
                        + [pid for pid, _ in r["r1"].sparse_scores[:50]])
            pools[(r["qid"], "m45")] = dedup(rank[:45] + h5)
            pools[(r["qid"], "union")] = dedup(h50 + rank[:50])
            qtexts[r["qid"]] = newonly.build(r["q"], kept, r["r1"].seeds)
        out = {}
        for tier in ("m45", "union"):
            pools_q = {qid: pools[(qid, tier)] for qid in qids}
            ranked = runner.rerank(f"pb_{tag}_{tier}_s{args.seed}",
                                   pools_q, qtexts)
            h10, _ = runner.hit_arrays(ranked, qids)
            out[tier] = float(h10.mean()) * 100
        import numpy as np
        return out, float(np.mean(n_removed))

    print("\n  项4/5 剔除实验（gold 反事实；基线 = 未剔除）：")
    for tier in ("m45", "union"):
        pools_q = {qid: pools_base[(qid, tier)] for qid in qids}
        ranked = runner.rerank(f"pb_base_{tier}_s{args.seed}",
                               pools_q, qtexts_base)
        h10, _ = runner.hit_arrays(ranked, qids)
        base = float(h10.mean()) * 100
        outA, nA = eval_variant("exclSF", lambda c: c != "self-feedback")
        outB, nB = eval_variant("exclBR", lambda c: c != "bridge")
        print(f"    [{tier}] 基线 {base:.1f} | A 剔 self-feedback"
              f"（{nA:.1f} 词/q）→ {outA[tier]:.1f}"
              f"（Δ {outA[tier] - base:+.1f}）| B 剔 bridge"
              f"（{nB:.1f} 词/q）→ {outB[tier]:.1f}"
              f"（Δ {outB[tier] - base:+.1f}）")
    print("\n  参考：bridge 0.5/5、self-feedback 1.9；剔 bridge −20.2/−20.3、"
          "剔 SF −3.3/−5.2；每词影响比 ≈60×（ANCHORS.md §5）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
