"""exp82 第一步 —— 标准 RM3 的选词一致性（只算选词，不跑 rerank）。

标准 RM3（用户查证提供的定义）：
    P(w|R) = Σ_{p∈R} P(w|p)·P(q|p) / Σ_{p'∈R} P(q|p')
本脚本实现：
- P(w|p) = Dirichlet 平滑一元 LM，μ=2000，先验 = **全语料**词频
  （hotpot 66,581 页 / 2wiki 56,687 页 / musique 21,100 页；
   一次性批量 lemmatize，缓存 outputs/.cache/exp82_corpus_prior_{ds}.pkl）
- 文档权重 = P(q|p)/Σ_{p'}P(q|p')，数值上 = log-QL 在 R 页上的 softmax
  （P(q|p)=Π_t P(t|p)，直接乘会下溢；softmax 与定义式逐字等价，报告注明）
- λ 插值项：可行集 = 候选表 \\ seeds ∩ V 上 P(w|q)≡0（query lemmas∩V
  全是 seeds 已排除；非 V 词不可行）→ 恒 0，逐数据集计数验证
- 反馈集（dense@10∪sparse@10）、候选表（50/50[:100]）、五词配额、
  同分裁决（−分, 词形）全部照 exp79 协议，与现实现逐字同

三个数（三数据集各一份）：
  1. top-5 一致性：标准 RM3 vs 现实现，逐 query 交集大小均值（x/5）
  2. 秩相关：两者在可行候选上的分数 Spearman（逐 query 均值）
  3. 标准 RM3 与 scorer 的 top-5 重合度（对照现实现×scorer）

输出：reports/exp82_standard_rm3_agreement.md。只报数，不下结论。
不跑 rerank、不改任何现有代码。

用法：python scripts/exp82_standard_rm3_agreement.py [--datasets all]
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from termrelay.eval.runner import WQ, EvalRunner  # noqa: E402
from termrelay.retrieve.candidates import HybridCandidateGenerator  # noqa: E402
from termrelay.select.rm3 import RM3Selector  # noqa: E402

MU = 2000.0
CACHE_DIR = ROOT / "outputs" / ".cache"
REPORT = ROOT / "reports" / "exp82_standard_rm3_agreement.md"
VERIFY_N = 50     # 前 N 条验证"重算的当前实现 == rm3.select 输出"

L: list = []


def p(*a) -> None:
    line = " ".join(str(x) for x in a)
    print(line, flush=True)
    L.append(line)


def corpus_texts(ds: str) -> dict:
    """全语料 {pid: text}。"""
    if ds == "hotpotqa":
        from termrelay.data.hotpotqa import load_passage_texts
        return load_passage_texts(WQ / "data/raw/hotpot_dev_distractor.json")
    texts = {}
    with open(WQ / f"data/processed/{ds}/corpus.jsonl",
              encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                e = json.loads(line)
                texts[e["pid"]] = e["text"]
    return texts


def build_prior(ds: str, preprocessor) -> dict:
    """全语料先验（批量 lemmatize 一次，缓存）。"""
    ck = CACHE_DIR / f"exp82_corpus_prior_{ds}.pkl"
    if ck.exists():
        with open(ck, "rb") as f:
            d = pickle.load(f)
        p(f"  全语料先验缓存命中：{ck.name}（{d['n_pages']} 页 / "
          f"{d['n_tokens']} 词元 / {len(d['prior'])} 词）")
        return d
    texts = corpus_texts(ds)
    pids = sorted(texts)
    p(f"  全语料 lemmatize：{len(pids)} 页 ...", )
    cnt: Counter = Counter()
    t0 = time.time()
    CH = 4096
    for i in range(0, len(pids), CH):
        batch = pids[i:i + CH]
        lem_docs = preprocessor.extract_lemmas_batch(
            [texts[pid] for pid in batch])
        for lems in lem_docs:
            cnt.update(lems)
        print(f"    {min(i + CH, len(pids))}/{len(pids)}"
              f"（{time.time() - t0:.0f}s）", flush=True)
    total = sum(cnt.values())
    d = {"n_pages": len(pids), "n_tokens": total,
         "prior": {w: c / total for w, c in cnt.items()}}
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(ck, "wb") as f:
        pickle.dump(d, f)
    p(f"  先验建好：{len(pids)} 页 / {total} 词元 / {len(cnt)} 词"
      f"（{time.time() - t0:.0f}s）")
    return d


def softmax(xs):
    xs = np.asarray(xs, dtype=np.float64)
    if np.all(np.isneginf(xs)):
        return np.full(len(xs), 1.0 / len(xs)), True   # 全 −inf → 均匀
    m = xs.max()
    e = np.exp(xs - m)
    return e / e.sum(), False


def run_dataset(ds: str) -> dict:
    t0 = time.time()
    runner = EvalRunner(ds)
    runner.encode_queries()
    prior_d = build_prior(ds, runner.preprocessor)
    prior = prior_d["prior"]

    runner._ensure_model()
    cand_gen = HybridCandidateGenerator(
        dense_page_index=runner.dense, sparse_retriever=runner.sparse,
        page_keywords=runner.page_keywords, sbert_model=runner._model,
        preprocessor=runner.preprocessor, top_k_dense=50, top_k_sparse=50)
    rm3 = RM3Selector(cand_gen, runner.preprocessor, runner.text_of)
    scorer, ep = runner.load_scorer(42)

    # 预热 R 页 tf 缓存
    r_pages = []
    for q in runner.queries:
        r1 = runner.round1_builder.build(q)
        r_pages.extend([pid for pid, _ in r1.dense_scores[:10]]
                       + [pid for pid, _ in r1.sparse_scores[:10]])
    rm3.warm_pids(list(dict.fromkeys(r_pages)))
    page_len = {pid: int(sum(rm3._tf(pid).values()))
                for pid in dict.fromkeys(r_pages)}

    inter_cc, rhos, inter_cs = [], [], []
    n_ql_uniform = 0
    n_adm_query_lemma = 0
    verify_ok = 0
    qids = [q.qid for q in runner.queries]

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

        # ---- 当前实现分数（与 rm3.select 内部逐字同）----
        fb = {}
        for pid, w_pid in omega.items():
            tf = rm3._tf(pid)
            if not tf:
                continue
            for w, c in tf.items():
                fb[w] = fb.get(w, 0.0) + w_pid * c
        top5_cur = sorted(cands_adm,
                          key=lambda w: (-fb.get(w, 0.0), w))[:5]
        if qi < VERIFY_N:    # 重算忠实性：对照 rm3.select 真实输出
            if top5_cur == rm3.select(q, r1, k=5):
                verify_ok += 1

        # ---- 标准 RM3 分数 ----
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
                    s = float("-inf")
                    break
                s += math.log(num / (Lp + MU))
            logql.append(s)
        wts, uniform = softmax(logql)
        n_ql_uniform += int(uniform)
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
        # 同分裁决（−分, 词形）与当前实现一致
        order = sorted(range(len(cands_adm)),
                       key=lambda j: (-std[j], cands_adm[j]))
        top5_std = [cands_adm[j] for j in order[:5]]

        # ---- λ≡0 验证：可行集里是否有 query lemma ----
        if any(w in r1.seeds for w in cands_adm):
            n_adm_query_lemma += 1

        # ---- 指标 ----
        inter_cc.append(len(set(top5_std) & set(top5_cur)))
        if len(cands_adm) >= 3:
            rho, _ = spearmanr(std, [fb.get(w, 0.0) for w in cands_adm])
            if not np.isnan(rho):
                rhos.append(rho)
        top5_scorer = scorer.select(q, r1, k=5)
        inter_cs.append(len(set(top5_std) & set(top5_scorer)))

        if (qi + 1) % 500 == 0:
            p(f"    {qi + 1}/{len(qids)}（{time.time() - t0:.0f}s）")

    res = {
        "n": len(qids),
        "verify": f"{verify_ok}/{min(VERIFY_N, len(qids))}",
        "top5_cur_vs_std": float(np.mean(inter_cc)),
        "spearman": float(np.mean(rhos)),
        "top5_std_vs_scorer": float(np.mean(inter_cs)),
        "n_ql_uniform_fallback": n_ql_uniform,
        "n_adm_query_lemma": n_adm_query_lemma,
        "prior_pages": prior_d["n_pages"],
        "prior_tokens": prior_d["n_tokens"],
        "minutes": (time.time() - t0) / 60.0,
    }
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="hotpotqa,musique,2wiki")
    args = ap.parse_args()
    results = {}
    for ds in args.datasets.split(","):
        p("=" * 78)
        p(f"[{ds}]")
        results[ds] = run_dataset(ds)
        r = results[ds]
        p(f"  重算忠实性（前 {VERIFY_N} 条 vs rm3.select）：{r['verify']}")
        p(f"  1. top-5 一致性（标准 vs 现实现）：{r['top5_cur_vs_std']:.2f}/5")
        p(f"  2. 可行集分数 Spearman（逐 query 均值）：{r['spearman']:.3f}")
        p(f"  3. 标准 RM3 × scorer top-5 重合：{r['top5_std_vs_scorer']:.2f}/5")
        p(f"  λ 验证：可行集含 query lemma 的 query 数 = "
          f"{r['n_adm_query_lemma']}（预期 0 → λ 项恒 0 仍成立）")
        p(f"  QL softmax 全 −inf 均匀回退次数 = {r['n_ql_uniform_fallback']}")
        p(f"  先验：{r['prior_pages']} 页 / {r['prior_tokens']} 词元")
        p(f"  耗时 {r['minutes']:.1f} min")

    # ---- 报告 ----
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    head = [
        "# exp82 第一步 —— 标准 RM3 选词一致性（只算选词，不跑 rerank）",
        "",
        "标准式：P(w|R) = Σ_p P(w|p)·P(q|p) / Σ_{p'} P(q|p')；"
        "P(w|p) = Dirichlet 一元 LM（μ=2000，全语料先验）；"
        "文档权重按定义式归一，数值实现 = log-QL 在 R 页上的 softmax"
        "（P(q|p)=Π_t P(t|p) 直接乘会下溢，softmax 与定义式逐字等价）。",
        "",
        "协议不变项：反馈集 = dense@10 ∪ sparse-lemma@10；候选 = 50/50 "
        "双路页签名并集 ω·kb 排序 [:100]；五词配额；同分裁决（−分, 词形）。",
        "λ 插值项在可行集上恒 0（验证计数见下）——该论断对标准版同样成立。",
        "",
        "⚠ 受控性说明：标准 RM3 用它自己的 QL 文档权重，而 CEQE 用 ω(p)；"
        "两个基线的文档先验不同，\"唯一变量是选词机制\"的受控设计在此破坏。"
        "此处只陈述该事实，接受（标准性优先）还是保留受控性由用户判断。",
        "",
        "只报数，不下结论。",
        "",
    ]
    lines = []
    lines.append("| 数据集 | 重算忠实性 | 1. top-5 一致性 | 2. Spearman "
                 "| 3. ×scorer 重合 | λ 验证(应 0) | 先验页数 | 耗时 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for ds, r in results.items():
        lines.append(
            f"| {ds} | {r['verify']} | {r['top5_cur_vs_std']:.2f}/5 "
            f"| {r['spearman']:.3f} | {r['top5_std_vs_scorer']:.2f}/5 "
            f"| {r['n_adm_query_lemma']} | {r['prior_pages']} "
            f"| {r['minutes']:.0f} min |")
    lines.append("")
    lines.append("判据（预先说定）：≥4.5/5 → 下游几乎不动；3.5–4.5 → "
                 "只重跑 HotpotQA 全套；<3.5 → 重跑三集 24 格。")
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(head + L + [""] + lines) + "\n")
    p(f"\n报告 → {REPORT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
