"""Table 3：GAR 头对头对比。薄脚本，只做配置组合。

迁自 diag_exp46_gar.py 的任务 1（头对头）评测装配。HotpotQA val 741，
All@5 / uns5，含延迟（延迟仅同表内可比；GAR 单次运行无 SD）。

TermRelay 臂：m45（TermRelay-S）/ union（TermRelay-D）+ Bare rerank，
3 种子 mean±SD。GAR 臂：gar.py 的 gar_run（打分器 = BGE reranker），
seed 池 = h50，预算 c ∈ {47, 111}（对齐 m45 46.8 / union 110.7 页），
图 = BM25（Table 3 主选）与 SBERT（对照）——迁移期间直接读旧结果缓存
exp46_gar_{kind}_h50_c{budget}.pkl（不重跑 GAR 主循环）。

参考锚（termrelay.tex Table 3，逐字见 ANCHORS.md）：
  TermRelay-S：46.8 页 / 110.7ms / All@5 75.2±0.4 / uns5 51.7±0.8
  GAR shallow：47.0 页 / 181.3ms / All@5 74.1 / uns5 50.0
  TermRelay-D：110.5 页 / 253.8ms / All@5 80.9±0.3 / uns5 63.8±0.4
  GAR deep：  111.0 页 / 327.9ms / All@5 76.5 / uns5 55.5
  图邻居命中（第二靶）：相似半区 56.4% → 不相似半区 13.8%；
  同分层 TermRelay 池覆盖 84.0 → 74.6；Jaccard 17.2%

用法：python experiments/gar_headtohead.py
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

from termrelay.eval.metrics import page_title  # noqa: E402
from termrelay.eval.runner import WQ, EvalRunner  # noqa: E402
from termrelay.pool.channel_a import ChannelAPool  # noqa: E402
from termrelay.query.expansion import Bare  # noqa: E402

SEEDS = (42, 43, 44)
GAR_CACHE = WQ / "data" / "processed" / "pseudo_labels" / ".cache"
REF = {  # Table 3（Pages / ms / All@5 / uns5）
    "TermRelay-S": (46.8, 110.7, 75.2, 51.7),
    "GAR shallow (bm25, h50, c=47)": (47.0, 181.3, 74.1, 50.0),
    "TermRelay-D": (110.5, 253.8, 80.9, 63.8),
    "GAR deep (bm25, h50, c=111)": (111.0, 327.9, 76.5, 55.5),
}


def solved5_flags(runner) -> dict:
    """gold ⊆ (dense@5 ∪ sparse-lemma@5)，title 级（hotpot 口径）。"""
    out = {}
    d5 = runner.dense.query([q.text for q in runner.queries],
                            runner._ensure_model(), top_k=5)
    for i, q in enumerate(runner.queries):
        pool5 = ({pid for pid, _ in d5[i]}
                 | {r.passage_id for r in
                    runner.sparse.retrieve(q.lemmas, top_k=5)})
        gold_titles = {page_title(t) for t in runner.gold_of(q.qid)}
        out[q.qid] = gold_titles <= {page_title(p) for p in pool5}
    return out


def all5_uns5(runner, ranked_top5, solved5, qids):
    hits_all, hits_uns, n_all, n_uns = 0, 0, 0, 0
    for qid in qids:
        top5 = ranked_top5.get(qid, [])
        titles = {page_title(p) for p in top5[:5]}
        hit = int({page_title(t) for t in runner.gold_of(qid)} <= titles)
        n_all += 1
        hits_all += hit
        if not solved5[qid]:
            n_uns += 1
            hits_uns += hit
    return hits_all / max(n_all, 1) * 100, hits_uns / max(n_uns, 1) * 100


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", default="bm25,sbert")
    args = ap.parse_args()

    runner = EvalRunner("hotpotqa")
    runner.encode_queries()
    qids = [q.qid for q in runner.queries]
    solved5 = solved5_flags(runner)
    bare = Bare()
    pool_s = ChannelAPool(runner.sparse, tier="s")
    pool_d = ChannelAPool(runner.sparse, tier="d")

    print("=" * 90)
    print("  TermRelay 臂（3 种子 mean±SD；谱系 warmstart_prf_p77 "
          "c_sp=2.740578）")
    print("=" * 90)
    for tier, pb, name in (("m45", pool_s, "TermRelay-S"),
                           ("union", pool_d, "TermRelay-D")):
        a5s, u5s, pages = [], [], []
        for seed in SEEDS:
            scorer, ep = runner.load_scorer(seed)
            pools, qtexts = {}, {}
            for q in runner.queries:
                r1 = runner.round1_builder.build(q)
                terms = scorer.select(q, r1, k=5)
                pools[q.qid] = pb.build(q, r1, terms)
                qtexts[q.qid] = bare.build(q, terms, r1.seeds)
                pages.append(len(pools[q.qid]))
            ranked = runner.rerank(f"gh_{tier}_s{seed}", pools, qtexts)
            top5 = {qid: ranked[qid][:5] for qid in qids}
            a5, u5 = all5_uns5(runner, top5, solved5, qids)
            a5s.append(a5)
            u5s.append(u5)
        print(f"  {name}: All@5 {np.mean(a5s):.1f}±{np.std(a5s):.1f}"
              f" / uns5 {np.mean(u5s):.1f}±{np.std(u5s):.1f}"
              f" / pages {np.mean(pages):.1f}")

    print("=" * 90)
    print("  GAR 臂（seed=h50；读 exp46 结果缓存，单次运行无 SD）")
    print("=" * 90)
    for kind in args.graphs.split(","):
        for c in (47, 111):
            ck = GAR_CACHE / f"exp46_gar_{kind}_h50_c{c}.pkl"
            if not ck.exists():
                print(f"  ⚠ 缺缓存 {ck.name}")
                continue
            with open(ck, "rb") as f:
                d = pickle.load(f)
            top5 = {qid: [pid for pid, _, _ in v["r1"][:5]]
                    for qid, v in d["res"].items()}
            a5, u5 = all5_uns5(runner, top5, solved5,
                               [q for q in qids if q in top5])
            npages = np.mean([v["n_scored"] for v in d["res"].values()])
            print(f"  GAR {kind} h50 c={c}: All@5 {a5:.1f} / uns5 {u5:.1f}"
                  f" / pages {npages:.1f}（rerank "
                  f"{d['stats']['rerank_ms'] / len(top5):.1f}ms/q 计分段）")

    print("\n  参考（Table 3）：")
    for k, v in REF.items():
        print(f"    {k}: pages {v[0]} / {v[1]}ms / All@5 {v[2]}"
              f" / uns5 {v[3]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
