"""只读审计：我们的 RM3Selector 与标准 RM3 的差异诊断（不改任何代码）。

标准 RM3（Abdul-Jaleel et al. 2004 谱系；用户查证提供）：
    P(w|R) = Σ_{p∈R} P(w|p) · P(q|p) / Σ_{p'∈R} P(q|p')
    （完整 RM3 = 上式与 λ·P(w|q) 插值）
    P(w|p) 通常为 Dirichlet 平滑页面语言模型（含页长归一）。

我们的实现（src/termrelay/select/rm3.py）：
    score(w) = Σ_{p∈R} ω(p) · tf_lemma(w, p)，ω(p) = Σ_paths 1/(1+rank0)
    raw lemma 计数，无平滑、无页长归一、无 query likelihood。

本脚本只产诊断数（HotpotQA val 741），不下"是不是 RM3"的结论：
  (a) top-5 词主源页长度分布 vs 全池 R 页长分布（raw tf 的长页偏向）
  (b) ω(p) 与 Dirichlet 一元 QL 分的逐 query Spearman 相关
      （QL 的语料先验取"全部 R 页合并"——池级先验，非全语料先验，
       此处仅为廉价近似，报告中标注）
  (c) fb=0 词进入 top-5 的情况（标准平滑下所有词分 > 0）

用法：python scripts/audit_rm3_vs_standard.py
"""

from __future__ import annotations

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
from scipy.stats import spearmanr  # noqa: E402

from termrelay.eval.runner import EvalRunner  # noqa: E402
from termrelay.select.rm3 import RM3Selector  # noqa: E402

MU = 2000.0    # Dirichlet μ（常用量级；此处仅诊断用，标注在案）


def main() -> int:
    runner = EvalRunner("hotpotqa")
    rm3 = RM3Selector(rm3_candidate_builder(runner), runner.preprocessor,
                      runner.text_of)

    # ---- 预热全部 R 页（tf 缓存）----
    r1s = []
    r_pages_all = []
    for q in runner.queries:
        r1 = runner.round1_builder.build(q)
        r1s.append(r1)
        r_pages_all.extend([pid for pid, _ in r1.dense_scores[:10]]
                           + [pid for pid, _ in r1.sparse_scores[:10]])
    r_pages_all = list(dict.fromkeys(r_pages_all))
    print(f"R 页总数（去重）= {len(r_pages_all)}，预热 tf 缓存 ...",
          flush=True)
    rm3.warm_pids(r_pages_all)

    # 页长（词元总数）与池级先验（全部 R 页合并）
    page_len = {pid: int(sum(rm3._tf(pid).values()))
                for pid in r_pages_all}
    total_tokens = sum(page_len.values())
    prior = {}
    for pid in r_pages_all:
        for w, c in rm3._tf(pid).items():
            prior[w] = prior.get(w, 0) + c
    prior = {w: c / total_tokens for w, c in prior.items()}
    print(f"池级先验词表 = {len(prior)} 词，总词元 = {total_tokens}"
          f"（QL 诊断用池级先验，非全语料先验）", flush=True)

    # ---- 逐 query 复算 rm3.select 内部量（与实现逐字同逻辑）----
    src_lens, pool_lens = [], []
    rhos = []
    n_adm_pos, n_top5_zero = [], []
    all_page_lens = np.array([page_len[p] for p in r_pages_all])

    for qi, q in enumerate(runner.queries):
        r1 = r1s[qi]
        cands, _ = rm3.candidate_builder.generate(q.text)
        cands = cands[:rm3.max_candidates]
        d10 = r1.dense_scores[:rm3.k_fb]
        s10 = r1.sparse_scores[:rm3.k_fb]
        omega = {}
        for route in (d10, s10):
            for r0, (pid, _sc) in enumerate(route):
                omega[pid] = omega.get(pid, 0.0) + 1.0 / (r0 + 1)
        fb = {}
        for pid, w_pid in omega.items():
            tf = rm3._tf(pid)
            if not tf:
                continue
            for w, c in tf.items():
                fb[w] = fb.get(w, 0.0) + w_pid * c
        cands_adm = [w for w in cands
                     if w not in r1.seeds and w in r1.vocab]
        top5 = sorted(cands_adm,
                      key=lambda w: (-fb.get(w, 0.0), w))[:5]

        # (a) top-5 词的主源页（argmax_p ω·tf）长度
        for w in top5:
            best_pid, best_v = None, -1.0
            for pid, w_p in omega.items():
                v = w_p * rm3._tf(pid).get(w, 0)
                if v > best_v:
                    best_v, best_pid = v, pid
            if best_pid is not None:
                src_lens.append(page_len[best_pid])
        pool_lens.extend(page_len[pid] for pid in omega)

        # (b) ω vs Dirichlet QL（逐 query，R 页上 Spearman）
        ql = []
        pids_ordered = list(omega.keys())
        for pid in pids_ordered:
            tf = rm3._tf(pid)
            L = page_len[pid]
            s = 0.0
            for t in q.lemmas:
                pc = prior.get(t, 0.0)
                s += np.log((tf.get(t, 0) + MU * pc) / (L + MU))
            ql.append(s)
        w_vec = np.array([omega[pid] for pid in pids_ordered])
        if len(pids_ordered) >= 3:
            rho, _ = spearmanr(w_vec, np.array(ql))
            if not np.isnan(rho):
                rhos.append(rho)

        # (c) fb=0 词与 top-5
        n_pos = sum(1 for w in cands_adm if fb.get(w, 0.0) > 0.0)
        n_adm_pos.append(n_pos)
        n_top5_zero.append(sum(1 for w in top5 if fb.get(w, 0.0) == 0.0))

        if (qi + 1) % 200 == 0:
            print(f"  {qi + 1}/{len(runner.queries)}", flush=True)

    # ---- 输出 ----
    src = np.array(src_lens)
    pool = np.array(pool_lens)
    rhos = np.array(rhos)
    print("\n" + "=" * 78)
    print("(a) 页长分布（词元数；raw tf 是否偏向长页）")
    print(f"    top-5 词主源页：n={len(src)} mean {src.mean():.1f} "
          f"中位 {np.median(src):.0f} p25 {np.percentile(src, 25):.0f} "
          f"p75 {np.percentile(src, 75):.0f}")
    print(f"    全池 R 页　　：n={len(pool)} mean {pool.mean():.1f} "
          f"中位 {np.median(pool):.0f} p25 {np.percentile(pool, 25):.0f} "
          f"p75 {np.percentile(pool, 75):.0f}")
    print(f"    全语料索引页（参照）：mean {all_page_lens.mean():.1f} "
          f"中位 {np.median(all_page_lens):.0f}")
    print("\n(b) ω(p) 与 Dirichlet QL 的逐 query Spearman"
          f"（μ={MU:.0f}，池级先验）")
    print(f"    n={len(rhos)} mean {rhos.mean():.3f} "
          f"中位 {np.median(rhos):.3f} min {rhos.min():.3f} "
          f"p10 {np.percentile(rhos, 10):.3f}")
    print(f"    ρ≥0.9 占比 {(rhos >= 0.9).mean()*100:.1f}%；"
          f"ρ≥0.7 占比 {(rhos >= 0.7).mean()*100:.1f}%")
    print("\n(c) fb=0 词情况（标准平滑下所有词分 > 0）")
    print(f"    可行候选中 fb>0 个数：mean {np.mean(n_adm_pos):.1f} "
          f"min {np.min(n_adm_pos)}")
    print(f"    top-5 含 fb=0 词的 query 数：{sum(1 for x in n_top5_zero if x)}"
          f" / {len(n_top5_zero)}；此类词总数 {sum(n_top5_zero)}")
    print("\n只报数，不下结论。")
    return 0


def rm3_candidate_builder(runner):
    from termrelay.retrieve.candidates import HybridCandidateGenerator
    runner._ensure_model()
    return HybridCandidateGenerator(
        dense_page_index=runner.dense, sparse_retriever=runner.sparse,
        page_keywords=runner.page_keywords, sbert_model=runner._model,
        preprocessor=runner.preprocessor, top_k_dense=50, top_k_sparse=50)


if __name__ == "__main__":
    sys.exit(main())
