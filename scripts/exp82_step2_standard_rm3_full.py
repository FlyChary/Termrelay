"""exp82 第二步 —— 标准 RM3 全量重跑（三集 12 格）。

已定：
- exp82-1 一致性 1.68–1.93/5 触发第三分支，必须重跑
- 标准性优先：标准 RM3 用它自己的 QL 文档权重；CEQE 保持 ω(p)
  （CEQE 原论文口径 = 首轮检索分 softmax，我们因 dense/sparse 不可比
   而代以 ω）；ω 变体保留为附录对照，不丢弃
- CEQE 与 TermRelay 现有结果不动（协议未变）

格：标准 RM3 × {S, D} × {A-only, A+B} × 3 数据集 = 12 格。
每格报 All@10 / All@5 / 池覆盖率 / 实测平均页数；
与 ω 变体（exp81 现实现值）逐格对照；三方 top-5 重合（标准 RM3 ×
CEQE × scorer，CEQE/scorer 词取自 exp81 JSONL）；逐 query 覆盖包含；
相对 TermRelay 的 paired bootstrap 95% CI（TR 逐 query hits 取自
exp81 JSONL）。

口径记录（报告逐集报）：
1. QL 回退：含全语料未见 lemma 的 query，QL 全 −inf → 均匀文档权重；
   报比例并给出 OOV lemma 例（原因：Dirichlet 只向语料先验插值，
   语料词表外的词 P(t)=0，整个 query likelihood 归零——不是平滑参数
   问题，是词表外词）。
2. Dirichlet μ=2000、全语料先验（hotpot 66,581 页 / musique 21,100 /
   2wiki 56,687；先验缓存 = exp82-1 产物）。
3. λ 插值项在可行集上恒 0（exp82-1 已验证 0/741、0/2417、0/12576）。

输出：reports/exp82_step2_standard_rm3_full.md + 同名 .jsonl
（schema 沿用 exp81，selector="rm3_standard"）。

用法（每集跑完即贴，再跑下一集）：
    python scripts/exp82_step2_standard_rm3_full.py --dataset hotpotqa
    python scripts/exp82_step2_standard_rm3_full.py --dataset musique
    python scripts/exp82_step2_standard_rm3_full.py --dataset 2wiki
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import numpy as np  # noqa: E402

from termrelay.eval.runner import WQ, EvalRunner  # noqa: E402
from termrelay.eval.stats import paired_diff_ci  # noqa: E402
from termrelay.pool.channel_a import ChannelAPool  # noqa: E402
from termrelay.retrieve.candidates import HybridCandidateGenerator  # noqa: E402
from termrelay.select.rm3 import RM3Selector  # noqa: E402

MU = 2000.0
CACHE_DIR = ROOT / "outputs" / ".cache"
EXP81_JSONL = ROOT / "reports" / "exp81_baselines_full.jsonl"
REPORT = ROOT / "reports" / "exp82_step2_standard_rm3_full.md"
JSONL = ROOT / "reports" / "exp82_step2_standard_rm3_full.jsonl"
SEEDS = (42, 43, 44)

# exp81 ω 变体参照（All@10：S A / S+B / D A / D+B；覆盖 S/D；页数 S/D）
REF_W = {
    "hotpotqa": {"cells": (74.0, 74.0, 82.5, 82.7),
                 "cov": (75.2, 85.4), "pages": (46.8, 111.4)},
    "musique": {"cells": (29.6, 30.8, 33.0, 35.1),
                "cov": (37.5, 53.0), "pages": (47.0, 108.3)},
    "2wiki": {"cells": (43.6, 46.7, 43.3, 48.4),
              "cov": (51.3, 55.9), "pages": (47.4, 115.8)},
}

L: list = []


def p(*a) -> None:
    line = " ".join(str(x) for x in a)
    print(line, flush=True)
    L.append(line)


def softmax(xs):
    xs = np.asarray(xs, dtype=np.float64)
    if np.all(np.isneginf(xs)):
        return np.full(len(xs), 1.0 / len(xs)), True
    m = xs.max()
    e = np.exp(xs - m)
    return e / e.sum(), False


def load_exp81_rows(ds: str):
    """从 exp81 JSONL 读 ceqe 选词/覆盖 与 termrelay 逐 query hits。"""
    ceqe_top5, ceqe_cov = {}, {}
    tr_hits = {s: {} for s in SEEDS}
    with open(EXP81_JSONL, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec["dataset"] != ds:
                continue
            sel = rec["selector"]
            if sel == "ceqe" and rec["channel_b"] == "off":
                ceqe_top5[rec["query_id"]] = rec["selected_top5"]
                ceqe_cov[rec["query_id"]] = rec["pool_coverage"]
            elif sel.startswith("termrelay_s"):
                s = int(sel.split("_s")[1])
                tr_hits[s][rec["query_id"]] = rec["all10"]
    return ceqe_top5, ceqe_cov, tr_hits


def run_dataset(ds: str) -> dict:
    t0 = time.time()
    runner = EvalRunner(ds)
    runner.encode_queries()

    ck = CACHE_DIR / f"exp82_corpus_prior_{ds}.pkl"
    with open(ck, "rb") as f:
        prior_d = pickle.load(f)
    prior = prior_d["prior"]
    p(f"  先验：{prior_d['n_pages']} 页 / {prior_d['n_tokens']} 词元"
      f"（缓存 {ck.name}）")

    runner._ensure_model()
    cand_gen = HybridCandidateGenerator(
        dense_page_index=runner.dense, sparse_retriever=runner.sparse,
        page_keywords=runner.page_keywords, sbert_model=runner._model,
        preprocessor=runner.preprocessor, top_k_dense=50, top_k_sparse=50)
    rm3 = RM3Selector(cand_gen, runner.preprocessor, runner.text_of)
    scorer, ep = runner.load_scorer(42)
    pool_s = ChannelAPool(runner.sparse, tier="s")
    pool_d = ChannelAPool(runner.sparse, tier="d")

    # R 页预热
    r_pages = []
    for q in runner.queries:
        r1 = runner.round1_builder.build(q)
        r_pages.extend([pid for pid, _ in r1.dense_scores[:10]]
                       + [pid for pid, _ in r1.sparse_scores[:10]])
    rm3.warm_pids(list(dict.fromkeys(r_pages)))
    page_len = {pid: int(sum(rm3._tf(pid).values()))
                for pid in dict.fromkeys(r_pages)}

    ceqe_top5, ceqe_cov, tr_hits = load_exp81_rows(ds)

    qids = [q.qid for q in runner.queries]
    words_std, pools_st, pools_sd = {}, {}, {}
    cov_st, cov_sd, cov_scorer_s = {}, {}, {}
    qtexts_on = {}
    n_fb, oov_lemmas = 0, set()
    inter_cs, inter_ce = [], []

    for qi, q in enumerate(runner.queries):
        r1 = runner.round1_builder.build(q)
        cands, _ = cand_gen.generate(q.text)
        cands = cands[:rm3.max_candidates]
        d10 = r1.dense_scores[:rm3.k_fb]
        s10 = r1.sparse_scores[:rm3.k_fb]
        omega = {}
        for route in (d10, s10):
            for r0, (pid, _sc) in enumerate(route):
                omega[pid] = omega.get(pid, 0.0) + 1.0 / (r0 + 1)
        cands_adm = [w for w in cands
                     if w not in r1.seeds and w in r1.vocab]

        # ---- 标准 RM3 分数（与 exp82-1 逐字同）----
        pids_R = list(omega.keys())
        logql = []
        for pid in pids_R:
            tf = rm3._tf(pid)
            Lp = page_len[pid]
            s = 0.0
            for t in q.lemmas:
                pc = prior.get(t, 0.0)
                num = tf.get(t, 0) + MU * pc
                if num <= 0.0:
                    oov_lemmas.add(t)
                    s = float("-inf")
                    break
                s += math.log(num / (Lp + MU))
            logql.append(s)
        wts, uniform = softmax(logql)
        n_fb += int(uniform)
        std = np.zeros(len(cands_adm))
        for i, pid in enumerate(pids_R):
            tf = rm3._tf(pid)
            denom = page_len[pid] + MU
            w_p = float(wts[i])
            if w_p == 0.0:
                continue
            for j, w in enumerate(cands_adm):
                std[j] += ((tf.get(w, 0) + MU * prior.get(w, 0.0))
                           / denom) * w_p
        order = sorted(range(len(cands_adm)),
                       key=lambda j: (-std[j], cands_adm[j]))
        top5 = [cands_adm[j] for j in order[:5]]
        words_std[q.qid] = top5

        # ---- 池与覆盖 ----
        ps = pool_s.build(q, r1, top5)
        pd_ = pool_d.build(q, r1, top5)
        pools_st[q.qid], pools_sd[q.qid] = ps, pd_
        gold = set(runner.gold_of(q.qid))
        if runner.spec["kind"] != "musique":
            cov_st[q.qid] = int(gold <= {x.split(" | ")[0] for x in ps})
            cov_sd[q.qid] = int(gold <= {x.split(" | ")[0] for x in pd_})
        else:
            cov_st[q.qid] = int(gold <= set(ps))
            cov_sd[q.qid] = int(gold <= set(pd_))
        qtexts_on[q.qid] = q.text + (" " + " ".join(top5) if top5 else "")

        # scorer S 池覆盖（包含关系用）+ 重合度
        terms_scorer = scorer.select(q, r1, k=5)
        ps_scorer = pool_s.build(q, r1, terms_scorer)
        if runner.spec["kind"] != "musique":
            cov_scorer_s[q.qid] = int(
                gold <= {x.split(" | ")[0] for x in ps_scorer})
        else:
            cov_scorer_s[q.qid] = int(gold <= set(ps_scorer))
        inter_cs.append(len(set(top5) & set(terms_scorer)))
        inter_ce.append(len(set(top5) & set(ceqe_top5.get(q.qid, []))))

        if (qi + 1) % 500 == 0:
            p(f"    选词+组池 {qi + 1}/{len(qids)}"
              f"（{time.time() - t0:.0f}s）")

    # ---- 12 格中本方的 4 格：rerank ----
    cells = {}
    qmap = {q.qid: q for q in runner.queries}
    bare_texts = {qid: qmap[qid].text for qid in qids}
    records = []
    for tier, pools in (("S", pools_st), ("D", pools_sd)):
        for ch, qtexts in (("off", bare_texts), ("on", qtexts_on)):
            ranked = runner.rerank(
                f"exp82s2_{ds}_{tier}_{ch}", pools, qtexts)
            h10, h5 = runner.hit_arrays(ranked, qids)
            cells[(tier, ch)] = {
                "all10": float(h10.mean()) * 100,
                "all5": float(h5.mean()) * 100,
                "cov": float(np.mean([cov_st[qid] if tier == "S"
                                      else cov_sd[qid] for qid in qids]))
                * 100,
                "pages": float(np.mean([len(pools[qid]) for qid in qids])),
                "h10": h10}
            for i, qid in enumerate(qids):
                records.append(dict(
                    query_id=qid, dataset=ds, selector="rm3_standard",
                    selected_top5=words_std[qid], tier=tier, channel_b=ch,
                    pool_page_ids=pools[qid],
                    pool_coverage=(cov_st if tier == "S"
                                   else cov_sd)[qid],
                    reranked_top10=ranked.get(qid, [])[:10],
                    all10=int(h10[i]), all5=int(h5[i])))
            p(f"  [{tier} {ch}] All@10 {cells[(tier, ch)]['all10']:.1f}"
              f" / All@5 {cells[(tier, ch)]['all5']:.1f}"
              f"（{time.time() - t0:.0f}s）")
    with open(JSONL, "a", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # ---- 汇总与对照 ----
    ref = REF_W[ds]
    keys = (("S", "off"), ("S", "on"), ("D", "off"), ("D", "on"))
    p("  与 ω 变体（exp81）逐格对照（All@10）：")
    for i, k in enumerate(keys):
        v = cells[k]["all10"]
        w = ref["cells"][i]
        p(f"    {k[0]}{' +B' if k[1] == 'on' else '   '}："
          f"标准 {v:.1f} vs ω {w:.1f}（Δ {v - w:+.1f}）")
    p(f"  覆盖%：S 标准 {cells[('S', 'off')]['cov']:.1f} vs ω "
      f"{ref['cov'][0]:.1f}；D 标准 {cells[('D', 'off')]['cov']:.1f} vs ω "
      f"{ref['cov'][1]:.1f}")
    p(f"  页数：S {cells[('S', 'off')]['pages']:.1f}（ω {ref['pages'][0]:.1f}）"
      f"；D {cells[('D', 'off')]['pages']:.1f}（ω {ref['pages'][1]:.1f}）")
    d_s = cells[("S", "on")]["all10"] - cells[("S", "off")]["all10"]
    d_d = cells[("D", "on")]["all10"] - cells[("D", "off")]["all10"]
    p(f"  Δ(A→A+B)：S {d_s:+.1f} / D {d_d:+.1f}"
      f"（ω 变体参照：hotpot 0.0/+0.2，musique +1.2/+2.1，"
      f"2wiki +3.1/+5.1）")
    p(f"  三方 top-5 重合（均值 x/5）：标准×scorer "
      f"{np.mean(inter_cs):.2f}、标准×CEQE {np.mean(inter_ce):.2f}"
      f"（CEQE×scorer 见 exp81，协议未变）")

    # 逐 query 覆盖包含（S 池，二值覆盖，严格多覆盖计数）
    st_gt_ce = sum(1 for qid in qids
                   if cov_st[qid] and not ceqe_cov.get(qid, 0))
    ce_gt_st = sum(1 for qid in qids
                   if ceqe_cov.get(qid, 0) and not cov_st[qid])
    st_gt_sc = sum(1 for qid in qids
                   if cov_st[qid] and not cov_scorer_s[qid])
    sc_gt_st = sum(1 for qid in qids
                   if cov_scorer_s[qid] and not cov_st[qid])
    p(f"  覆盖包含（S 池）：标准>CEQE {st_gt_ce} / CEQE>标准 {ce_gt_st}；"
      f"标准>scorer {st_gt_sc} / scorer>标准 {sc_gt_st}")

    # 相对 TermRelay paired bootstrap（逐 seed）
    p("  相对 TermRelay paired bootstrap 95% CI（Δ = 标准 − TR）：")
    for k in keys:
        cis = []
        for s in SEEDS:
            tr = np.array([tr_hits[s][qid] for qid in qids],
                          dtype=np.float64)
            r = paired_diff_ci(cells[k]["h10"], tr)
            cis.append(f"[{r['lo']:+.1f},{r['hi']:+.1f}]")
        p(f"    {k[0]}{' +B' if k[1] == 'on' else '   '}："
          + " / ".join(cis))

    p(f"  QL 回退：{n_fb}/{len(qids)}"
      f"（{n_fb / len(qids) * 100:.1f}%）query 因含全语料未见 lemma → "
      f"均匀文档权重；原因：Dirichlet 只向语料先验插值，词表外词 "
      f"P(t)=0，整个 query likelihood 归零（非平滑参数问题）。")
    p(f"    OOV lemma 例（前 15）：" +
      ", ".join(sorted(oov_lemmas)[:15]))
    p(f"  耗时 {(time.time() - t0) / 60.0:.1f} min")

    return {"cells": {f"{k[0]}_{k[1]}":
                      {kk: vv for kk, vv in v.items() if kk != "h10"}
                      for k, v in cells.items()},
            "d_s": d_s, "d_d": d_d, "n_fb": n_fb, "n": len(qids)}


def flush_report():
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    head = [
        "# exp82 第二步 —— 标准 RM3 全量重跑（三集 12 格）",
        "",
        "口径：标准 RM3 = Dirichlet μ=2000 全语料先验 + QL 文档权重"
        "（log-QL softmax，与定义式归一逐字等价）；λ 插值项在可行集上"
        "恒 0（exp82-1 已验证 0/741、0/2417、0/12576）。CEQE 保持 ω(p)"
        "（CEQE 原论文口径 = 首轮检索分 softmax，dense/sparse 不可比而代以"
        " ω）；ω 变体（exp81）保留为附录对照。CEQE 与 TermRelay 现有结果"
        "不动（协议未变）。",
        "",
        "QL 回退：含全语料未见 lemma 的 query，QL 全 −inf → 均匀文档权重；"
        "原因是词表外词使 P(t)=0、整个 query likelihood 归零——Dirichlet "
        "只向语料先验插值，救不了词表外词。逐集比例见各段。",
        "",
        "只报数。",
        "",
    ]
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(head + L) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True,
                    choices=["hotpotqa", "musique", "2wiki"])
    args = ap.parse_args()
    p("=" * 78)
    p(f"[{args.dataset}] exp82-2 标准 RM3")
    res = run_dataset(args.dataset)
    flush_report()
    p(f"\n报告 → {REPORT}；JSONL → {JSONL}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
