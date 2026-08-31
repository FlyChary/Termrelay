"""§6.2 选词来源六臂消融。薄脚本，只做配置组合。

迁自 diag_exp47_kw_necessity.py（HotpotQA val 741）。

六臂（每臂词表 → 纯 sparse 排名 → 镜像池 → rerank → All@5）：
  ① c1 纯 seeds（lemma sparse 排名）
  ② c2 top-50 随机(1-50)     —— 从 **scorer 的 top-50 非种子词**里抽
  ③ c3 QHead top-5（scorer 臂）
  ④ c4 idf 匹配随机(6-50)
  ⑤ c5 top-50 内随机(6-50)
  ⑥ c6 query 余弦 top-5（round-1 签名并集词表内）
镜像池（用户拍板，与 exp43 mN/u50 同构）：m45 口径 = sparse top-45 ∪ h5
（c 序在前）；union 口径 = h50 + sparse top-50（h 序在前）。
采样 rng 键 = exp47-s{S}-r{r}-{cell}，RS = (11, 22, 33)，状态跨 query 流动。

参考锚（termrelay.tex §6.2，HotpotQA All@5，浅/深两档；逐字见 ANCHORS.md）：
  seeds-only 68.7/73.8 | random 67.7/75.4 | IDF-matched 67.0/74.5 |
  query-cosine 64.1/74.5 | TermRelay 75.2/80.9
  增益：整体 +6.5/+7.1；seed-unsolved 层 +13.3/+14.7

用法：python experiments/ablation_term_source.py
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
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from termrelay.eval.runner import EvalRunner  # noqa: E402
from termrelay.select.features import build_idf  # noqa: E402
from termrelay.select.heuristics import (CosineTop,  # noqa: E402
                                         IdfMatchedRandom, RandomFromScorer,
                                         SeedsOnly)

SEEDS = (42, 43, 44)
RS = (11, 22, 33)               # 采样种子（固定记录，可复现）
CELLS = ("c1", "c2", "c3", "c4", "c5", "c6")
CELL_NAME = {"c1": "① 纯 seeds", "c2": "② top-50 随机(1-50)",
             "c3": "③ QHead top-5", "c4": "④ idf 匹配随机(6-50)",
             "c5": "⑤ top-50 内随机(6-50)", "c6": "⑥ query 余弦 top-5"}


def dedup(pids):
    out, seen = [], set()
    for x in pids:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def pools_from_ranking(rank_by_q, h5_by_q, h50_by_q):
    """纯 sparse 排名 → 四种池（逐字同 exp47）。"""
    out = {"cov": {}, "sp5": {}, "m45": {}, "u50": {}}
    for qid, r in rank_by_q.items():
        out["cov"][qid] = r[:80]
        out["sp5"][qid] = r[:5]
        out["m45"][qid] = dedup(r[:45] + h5_by_q[qid])
        out["u50"][qid] = dedup(h50_by_q[qid] + r[:50])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="hotpotqa")
    args = ap.parse_args()
    for ds in args.datasets.split(","):
        print("=" * 90)
        print(f"  [{ds}] 六臂词源消融")
        print("=" * 90)
        runner = EvalRunner(ds)
        runner.encode_queries()
        qids = [q.qid for q in runner.queries]
        idf_vec = build_idf(runner.sparse.matrix)

        # c6 词嵌入：round-1（@10）签名并集域全覆盖
        dom_words = set()
        r1_by_q = {}
        for q in runner.queries:
            r1 = runner.round1_builder.build(q)
            r1_by_q[q.qid] = r1
            pids10 = ({pid for pid, _ in r1.dense_scores[:10]}
                      | {pid for pid, _ in r1.sparse_scores[:10]})
            dom_words |= {kw for pid in pids10
                          for kw, _ in runner.page_keywords.get(pid, [])
                          if kw in r1.vocab}
        kw_to_emb = {w: e for w, e in zip(
            sorted(dom_words), runner.encode(sorted(dom_words)))}

        h5_by_q, h50_by_q = {}, {}
        for q in runner.queries:
            r1 = r1_by_q[q.qid]
            h5_by_q[q.qid] = dedup([pid for pid, _ in r1.dense_scores[:5]]
                                   + [pid for pid, _ in r1.sparse_scores[:5]])
            h50_by_q[q.qid] = dedup([pid for pid, _ in r1.dense_scores[:50]]
                                    + [pid for pid, _ in r1.sparse_scores[:50]])

        for seed in SEEDS:
            scorer, ep = runner.load_scorer(seed)
            print(f"  --- s{seed}/ep{ep} ---")
            terms_c3 = {q.qid: scorer.select(q, r1_by_q[q.qid], k=5)
                        for q in runner.queries}
            arms = {"c1": SeedsOnly(), "c3": None}
            for r in RS:
                rng_st = {c: random.Random(f"exp47-s{seed}-r{r}-{c}")
                          for c in ("c2", "c4", "c5")}
                arms[f"c2r{r}"] = RandomFromScorer(scorer, rng_st["c2"],
                                                   ranks="1-50")
                arms[f"c4r{r}"] = IdfMatchedRandom(scorer, rng_st["c4"],
                                                   idf_vec,
                                                   runner.sparse.keyword_to_id)
                arms[f"c5r{r}"] = RandomFromScorer(scorer, rng_st["c5"],
                                                   ranks="6-50")
            arms["c6"] = CosineTop(runner.page_keywords, kw_to_emb)

            for arm, sel in arms.items():
                rank_by_q = {}
                for q in runner.queries:
                    r1 = r1_by_q[q.qid]
                    if arm == "c3":
                        words = terms_c3[q.qid]
                    elif arm == "c1":
                        rank_by_q[q.qid] = [
                            x.passage_id for x in
                            runner.sparse.retrieve(q.lemmas, top_k=80)]
                        continue
                    else:
                        words = sel.select(q, r1, k=5)
                    vocab_k = sorted(r1.seeds) + list(words)
                    rank_by_q[q.qid] = [
                        x.passage_id for x in
                        runner.sparse.retrieve(vocab_k, top_k=80)]
                pools = pools_from_ranking(rank_by_q, h5_by_q, h50_by_q)
                for tier in ("m45", "u50"):
                    pools_q = pools[tier]
                    qtexts = {qid: q.text for q in runner.queries
                              for qid in [q.qid]}
                    ranked = runner.rerank(
                        f"ts_{ds}_{arm}_{tier}_s{seed}", pools_q, qtexts)
                    h10, h5 = runner.hit_arrays(ranked, qids)
                    print(f"    {CELL_NAME.get(arm, arm):<22s} [{tier}]"
                          f" All@5 {h5.mean()*100:.1f}"
                          f" / All@10 {h10.mean()*100:.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
