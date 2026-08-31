"""exp81 —— RM3 与 CEQE-MaxPool 三数据集全量（24 格）。

目的：论文 §6.2 补强基线比较。核心问题：
  1. scorer 选词是否优于已有 PRF 方法（RM3/CEQE）？
  2. Channel B 对 RM3/CEQE 选出的词是否也有效？（若有效 → 贡献是
     relay 机制而非 scorer 本身）

24 格 = 2 selectors（RM3/CEQE）× 3 datasets × 2 tiers（S/D）×
        2 channels（A-only / A+B）。RM3/CEQE 确定性，单次；
        TermRelay 对照侧取现有三种子缓存值。

协议（已验证，逐字沿用）：
  R = dense-10 ∪ sparse-lemma-10 并集；ω(p) = Σ_paths 1/(1+rank)；
  候选 = 50/50 双路页签名并集 ω·kb 排序 [:100] \\ S；输出恰 5 词；
  下游 Channel A（P_S = σ45∪h5 / P_D = σ50∪h50，σ = sparse(W1,100)，
  W1 = seeds 字母序 + 5 词）/ Channel B（new-only：question + 5 词，
  空回退）/ reranker 全不变。

口径声明（写进报告）：
  - CEQE 页嵌入缓存：HotpotQA 复用旧仓库产物（逐位可比）；2Wiki/MuSiQue
    为新建缓存（outputs/.cache/ceqe_page_terms_{ds}.pkl），不是逐位可比
    （重编码有 fp16 末位风险）。
  - R 页数分布浮动 10–20（中位 17），与官方固定 PRF 篇数设定不同；
    R 是三方共享的同一份输入，不影响可比性。只记口径差异，不对深度
    浮动作好坏推断。

判读（预先说定，不得事后找理由）：
  - 三者 A→A+B 增益同量级 → relay 可迁移，贡献写成机制
  - RM3/CEQE 增益明显更小 → Channel B 依赖 scorer 选词性质，
    两者共同构成贡献
  - 无增益或为负 → 如实报，限制 relay 主张的普适性
  ⚠ 24 格全报，不得只报对 TermRelay 有利的格。

报锚格式：<数据集> <selector> <tier> <channel_b> <ckpt族/常数> → 指标

输出：reports/exp81_baselines_full.md + .jsonl（schema 沿用 exp79：
query_id/dataset/selector/selected_top5/tier/channel_b/pool_page_ids/
pool_coverage/reranked_top10/all10/all5）。

用法：
    python scripts/exp81_baselines_full.py --dataset hotpotqa
    python scripts/exp81_baselines_full.py --dataset musique
    python scripts/exp81_baselines_full.py --dataset 2wiki
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from termrelay.eval.metrics import page_title  # noqa: E402
from termrelay.eval.runner import WQ, EvalRunner  # noqa: E402
from termrelay.eval.stats import paired_diff_ci  # noqa: E402
from termrelay.pool.channel_a import ChannelAPool  # noqa: E402
from termrelay.retrieve.candidates import HybridCandidateGenerator  # noqa: E402
from termrelay.select.ceqe import CEQESelector  # noqa: E402
from termrelay.select.rm3 import RM3Selector  # noqa: E402

SEEDS = (42, 43, 44)
CEQE_MODEL = str(WQ / "models" / "bert-base-uncased")
CEQE_MODEL_TAG = "models/bert-base-uncased"   # 旧缓存 config 键（逐字）
OLD_HOT_CACHE = WQ / "data" / "processed" / "pseudo_labels" / ".cache"
REPORT_MD = ROOT / "reports" / "exp81_baselines_full.md"
REPORT_JSONL = ROOT / "reports" / "exp81_baselines_full.jsonl"

R_LINES: list = []


def p(*a) -> None:
    line = " ".join(str(x) for x in a)
    print(line, flush=True)
    R_LINES.append(line)


def dedup(pids):
    out, seen = [], set()
    for x in pids:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


# ----------------------------------------------------------------------
# TermRelay 对照侧：现有三种子缓存（不补跑）
# ----------------------------------------------------------------------
def control_caches(ds: str, runner: EvalRunner, seed: int) -> dict:
    ep = runner.epoch_of(seed)
    if ds == "hotpotqa":
        d = OLD_HOT_CACHE
        return {"S_off": d / f"exp77_m45_s{seed}_k10.pkl",
                "S_on": d / f"exp77_m45_qexp_s{seed}_k10.pkl",
                "D_off": d / f"exp77_union_s{seed}_k10.pkl",
                "D_on": d / f"exp77_union_qexp_s{seed}_k10.pkl"}
    cd = WQ / "data" / "processed" / ds / ".cache"
    m45_new = 60 if ds == "2wiki" else 63
    return {"S_off": cd / f"exp50_rerank_{ds}_s{seed}_argmax_ep{ep}_m45_k10.pkl",
            "S_on": cd / f"exp{m45_new}_newonly_m45_{ds}_s{seed}_k10.pkl",
            "D_off": cd / f"exp78_c10_{ds}_s{seed}_k10.pkl",
            "D_on": cd / f"exp78_c11_{ds}_s{seed}_k10.pkl"}


def coverage_set(runner: EvalRunner, pool_pids, qid: str) -> set:
    """gold ∩ 池覆盖（hotpot/2wiki title 级，musique pid 级）。"""
    gold = set(runner.gold_of(qid))
    if runner.spec["kind"] == "musique":
        return gold & set(pool_pids)
    return gold & {page_title(x) for x in pool_pids}


def cov_indicator(runner, pool_pids, qid) -> int:
    return int(len(coverage_set(runner, pool_pids, qid))
               == len(set(runner.gold_of(qid))))


# ----------------------------------------------------------------------
# 单数据集
# ----------------------------------------------------------------------
def run_dataset(ds: str, records: list) -> dict:
    t0 = time.time()
    runner = EvalRunner(ds)
    runner.encode_queries()
    runner._ensure_model()
    device = runner.device
    qids = [q.qid for q in runner.queries]
    qmap = {q.qid: q for q in runner.queries}
    p(f"  [{ds}] n = {len(qids)}，device = {device}")

    # ---- 三个 selector ----
    cand_gen = HybridCandidateGenerator(
        dense_page_index=runner.dense, sparse_retriever=runner.sparse,
        page_keywords=runner.page_keywords, sbert_model=runner._model,
        preprocessor=runner.preprocessor, top_k_dense=50, top_k_sparse=50)
    rm3 = RM3Selector(cand_gen, runner.preprocessor, runner.text_of)
    if ds == "hotpotqa":
        ceqe_cache = OLD_HOT_CACHE / "exp80_ceqe_page_terms.pkl"
        ceqe_tag = CEQE_MODEL_TAG      # 复用旧仓库缓存（逐位可比）
    else:
        ceqe_cache = ROOT / "outputs" / ".cache" / f"ceqe_page_terms_{ds}.pkl"
        ceqe_tag = None                # 新建缓存（非逐位可比，口径声明）
    ceqe = CEQESelector(cand_gen, runner.text_of, model_path=CEQE_MODEL,
                        device=device, cache_path=ceqe_cache,
                        cache_model_tag=ceqe_tag)
    p(f"  CEQE 页嵌入缓存：{ceqe_cache.name}（config 命中 "
      f"{len(ceqe._cache)} 页）")
    scorer, ep42 = runner.load_scorer(42)

    # ---- round1 + 批量预热（R = dense@10 ∪ sparse@10，三方共享）----
    r1_by_q, r_pages_all = {}, set()
    n_r_pages = []
    for q in runner.queries:
        r1 = runner.round1_builder.build(q)
        r1_by_q[q.qid] = r1
        r_pids = dedup([pid for pid, _ in r1.dense_scores[:10]]
                       + [pid for pid, _ in r1.sparse_scores[:10]])
        n_r_pages.append(len(r_pids))
        r_pages_all.update(r_pids)
    n_r = np.array(n_r_pages)
    p(f"  R 页数分布：min {n_r.min()} / 中位 {int(np.median(n_r))} "
      f"/ max {n_r.max()}（口径声明：浮动 10–20，三方共享同一份输入）")
    p(f"  预热：{len(r_pages_all)} 个 R 页（RM3 批量 tf + CEQE 批量编码）")
    rm3.warm_pids(list(r_pages_all))
    ceqe.warm_pids(list(r_pages_all))

    # ---- 选词（RM3/CEQE/scorer 各 5 词）----
    words = {"rm3": {}, "ceqe": {}, "scorer": {}}
    t_sel = time.time()
    for i, q in enumerate(runner.queries):
        r1 = r1_by_q[q.qid]
        words["rm3"][q.qid] = rm3.select(q, r1, k=5)
        words["ceqe"][q.qid] = ceqe.select(q, r1, k=5)
        words["scorer"][q.qid] = scorer.select(q, r1, k=5)
        if (i + 1) % 500 == 0:
            p(f"    选词 {i + 1}/{len(qids)}（{time.time() - t_sel:.0f}s）")
    p(f"  选词完成（{time.time() - t_sel:.0f}s）")

    # ---- 诊断 1：三方 top-5 重合度（两两，均值 x/5）----
    ov = {}
    for a, b in (("ceqe", "rm3"), ("ceqe", "scorer"), ("rm3", "scorer")):
        tot = sum(len(set(words[a][qid]) & set(words[b][qid]))
                  for qid in qids)
        ov[(a, b)] = tot / len(qids)
    p(f"  诊断 1 三方 top-5 重合度（均值 x/5）：CEQE×RM3 "
      f"{ov[('ceqe', 'rm3')]:.2f} / CEQE×scorer {ov[('ceqe', 'scorer')]:.2f}"
      f" / RM3×scorer {ov[('rm3', 'scorer')]:.2f}"
      f"（100 条参考 2.65 / 0.88 / 0.84）")

    # ---- 8 格：2 selector × 2 tier × 2 channel ----
    pool_s = ChannelAPool(runner.sparse, tier="s")
    pool_d = ChannelAPool(runner.sparse, tier="d")
    cell_metrics = {}
    for sel in ("rm3", "ceqe"):
        for tier, pb in (("S", pool_s), ("D", pool_d)):
            pools, qtexts_on = {}, {}
            covs, npages = [], []
            for qid in qids:
                q, r1 = qmap[qid], r1_by_q[qid]
                pool = pb.build(q, r1, words[sel][qid])
                pools[qid] = pool
                w = words[sel][qid]
                qtexts_on[qid] = q.text + (" " + " ".join(w) if w else "")
                covs.append(cov_indicator(runner, pool, qid))
                npages.append(len(pool))
            ranked_off = runner.rerank(
                f"exp81_{ds}_{sel}_{tier}_Aoff", pools,
                {qid: qmap[qid].text for qid in qids})
            ranked_on = runner.rerank(
                f"exp81_{ds}_{sel}_{tier}_Aon", pools, qtexts_on)
            for ch, ranked in (("off", ranked_off), ("on", ranked_on)):
                h10, h5 = runner.hit_arrays(ranked, qids)
                key = (sel, tier, ch)
                cell_metrics[key] = {
                    "all10": float(h10.mean()) * 100,
                    "all5": float(h5.mean()) * 100,
                    "cov": float(np.mean(covs)) * 100,
                    "pages": float(np.mean(npages)),
                    "h10": h10, "h5": h5}
                for i, qid in enumerate(qids):
                    records.append(dict(
                        query_id=qid, dataset=ds, selector=sel,
                        selected_top5=list(words[sel][qid]), tier=tier,
                        channel_b=ch, pool_page_ids=pools[qid],
                        pool_coverage=covs[i],
                        reranked_top10=ranked.get(qid, [])[:10],
                        all10=int(h10[i]), all5=int(h5[i])))
            p(f"  [{sel} {tier}] A-off All@10 "
              f"{cell_metrics[(sel, tier, 'off')]['all10']:.1f} → A+B "
              f"{cell_metrics[(sel, tier, 'on')]['all10']:.1f}"
              f"（覆盖 {cell_metrics[(sel, tier, 'off')]['cov']:.1f}%，"
              f"页数 {cell_metrics[(sel, tier, 'off')]['pages']:.1f}）")

    # ---- TermRelay 对照（现有三种子缓存）----
    tr_hits = {}     # (tier, ch, seed) -> h10
    tr_metrics = {}  # (tier, ch) -> {"all10": [...], "all5": [...]} per seed
    for seed in SEEDS:
        caches = control_caches(ds, runner, seed)
        for cell, path in caches.items():
            tier, ch = cell.split("_")
            ch = {"off": "off", "on": "on"}[ch]
            with open(path, "rb") as f:
                ranked = pickle.load(f)
            h10, h5 = runner.hit_arrays(ranked, qids)
            tr_hits[(tier, ch, seed)] = h10
            tr_metrics.setdefault((tier, ch), {"a10": [], "a5": []})
            tr_metrics[(tier, ch)]["a10"].append(float(h10.mean()) * 100)
            tr_metrics[(tier, ch)]["a5"].append(float(h5.mean()) * 100)
            for i, qid in enumerate(qids):
                records.append(dict(
                    query_id=qid, dataset=ds,
                    selector=f"termrelay_s{seed}", selected_top5=[],
                    tier=tier, channel_b=ch, pool_page_ids=[],
                    pool_coverage=None,
                    reranked_top10=ranked.get(qid, [])[:10],
                    all10=int(h10[i]), all5=int(h5[i])))
    norm = runner.norm_of()
    p(f"  TermRelay 对照（{Path(runner.spec['ckpt_root']).name}，"
      f"c_sp={norm.c_sp:.6g}，3 种子 mean±std）：")
    for cell in (("S", "off"), ("S", "on"), ("D", "off"), ("D", "on")):
        m = tr_metrics[cell]
        p(f"    {cell[0]}{' +B' if cell[1] == 'on' else '   '}："
          f"All@10 {np.mean(m['a10']):.1f}±{np.std(m['a10']):.1f}"
          f" / All@5 {np.mean(m['a5']):.1f}±{np.std(m['a5']):.1f}")

    # ---- 诊断 2：逐 query 覆盖包含关系（S 池，严格超集计数）----
    # 三方 S 池：scorer 侧用当前选词重建（对照缓存里只有排名没有池）
    pools_s_sel = {"rm3": {}, "ceqe": {}, "scorer": {}}
    for sel in pools_s_sel:
        wmap = words[sel]
        for qid in qids:
            q, r1 = qmap[qid], r1_by_q[qid]
            pools_s_sel[sel][qid] = pool_s.build(q, r1, wmap[qid])
    cov_sets = {sel: {qid: coverage_set(runner, pools_s_sel[sel][qid], qid)
                      for qid in qids} for sel in pools_s_sel}
    strict = {}
    for a in ("rm3", "ceqe", "scorer"):
        for b in ("rm3", "ceqe", "scorer"):
            if a == b:
                continue
            strict[(a, b)] = sum(1 for qid in qids
                                 if cov_sets[a][qid] > cov_sets[b][qid])
    p("  诊断 2 逐 query 覆盖包含（S 池，严格多覆盖 query 数 ⊋）：")
    p("    " + " | ".join(f"{a}>{b} {strict[(a, b)]}"
                          for a, b in strict))
    p("    （100 条参考：scorer ⊇ 另两方、反向 0；若现互补，如实报）")

    # ---- 诊断 3：相对 TermRelay 的 paired bootstrap 95% CI ----
    p("  诊断 3 相对 TermRelay paired bootstrap 95% CI（Δ = 基线 − TR）：")
    ci_table = {}
    for sel in ("rm3", "ceqe"):
        for tier in ("S", "D"):
            for ch in ("off", "on"):
                base = cell_metrics[(sel, tier, ch)]["h10"]
                dis = []
                for seed in SEEDS:
                    r = paired_diff_ci(base, tr_hits[(tier, ch, seed)])
                    dis.append(r)
                ci_table[(sel, tier, ch)] = dis
                p(f"    {sel} {tier}{' +B' if ch == 'on' else '   '}："
                  + " / ".join(f"[{r['lo']:+.1f},{r['hi']:+.1f}]"
                               for r in dis)
                  + f"（Δ点估计 {np.mean([r['delta'] for r in dis]):+.1f}）")

    # ---- 格表汇总 ----
    p(f"\n  [{ds}] 8 格汇总（All@10 / All@5 / 覆盖% / 页数）：")
    p("  | selector | tier | channel_b | All@10 | All@5 | 覆盖 | 页数 |")
    p("  |---|---|---|---|---|---|---|")
    for sel in ("rm3", "ceqe"):
        for tier in ("S", "D"):
            for ch in ("off", "on"):
                m = cell_metrics[(sel, tier, ch)]
                p(f"  | {sel} | {tier} | {'A+B' if ch == 'on' else 'A'} "
                  f"| {m['all10']:.1f} | {m['all5']:.1f} "
                  f"| {m['cov']:.1f} | {m['pages']:.1f} |")
    p(f"  [{ds}] 耗时 {(time.time() - t0) / 60.0:.1f} min")
    return {"cell_metrics": {f"{k[0]}_{k[1]}_{k[2]}":
                             {kk: vv for kk, vv in v.items()
                              if kk in ('all10', 'all5', 'cov', 'pages')}
                             for k, v in cell_metrics.items()},
            "tr_metrics": {f"{k[0]}_{k[1]}": v
                           for k, v in tr_metrics.items()},
            "overlap": {f"{a}x{b}": v for (a, b), v in ov.items()},
            "strict": {f"{a}>{b}": v for (a, b), v in strict.items()},
            "ci": {f"{k[0]}_{k[1]}_{k[2]}": v
                   for k, v in ci_table.items()}}


def flush_report() -> None:
    REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
    header = [
        "# exp81 —— RM3 / CEQE-MaxPool 三数据集全量（24 格）",
        "",
        "协议：R = dense-10 ∪ sparse-lemma-10 并集；ω(p)=Σ 1/(1+rank)；"
        "候选 50/50[:100]\\S；输出恰 5 词；下游 Channel A/B/池/reranker 不变。",
        "",
        "## 口径声明",
        "- CEQE 页嵌入缓存：HotpotQA 复用旧仓库产物（逐位可比）；"
        "2Wiki/MuSiQue 为新建缓存，**不是逐位可比**（重编码 fp16 末位风险）。",
        "- R 页数分布浮动 10–20（中位 17），与官方固定 PRF 篇数设定不同；"
        "R 是三方共享的同一份输入，不影响可比性。只记口径差异，不对深度"
        "浮动作好坏推断。",
        "",
        "## 判读（预先说定）",
        "- 三者 A→A+B 增益同量级 → relay 可迁移，贡献写成机制",
        "- RM3/CEQE 增益明显更小 → Channel B 依赖 scorer 选词性质，"
        "两者共同构成贡献",
        "- 无增益或为负 → 如实报，限制 relay 主张的普适性",
        "",
    ]
    with open(REPORT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(header + R_LINES) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True,
                    choices=["hotpotqa", "musique", "2wiki"])
    args = ap.parse_args()

    records: list = []
    summary = run_dataset(args.dataset, records)

    # JSONL 追加（每数据集跑完即落盘）
    REPORT_JSONL.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_JSONL, "a", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    flush_report()
    p(f"\n  报告 → {REPORT_MD}")
    p(f"  JSONL → {REPORT_JSONL}（本批 {len(records)} 行）")
    # 摘要 JSON 供后续汇总
    with open(ROOT / "reports" / f"exp81_summary_{args.dataset}.json", "w",
              encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
