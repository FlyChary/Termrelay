"""exp88 —— U 词的实际抬升力，按 exp72 类型分层（零重训，纯稀疏 + scorer rank）。

背景（生产口径，exp85 定案）：
  |U∩V| 均值 13.66（训练候选表里真实抬升词数），贪心标签 |Y_q| 只 ~2 个。
  动机：13.66 里 bridge 仅约 0.9 个，其余多为 shared（双向抬升、自我抵消）。
  本诊断分清"13.66 个里真正单向有效的有多少"：把每个 U∩V 词单独加进
  seeds 重检索，看缺失 gold 页 M 的名次变化，**同时按 exp72 类型标注**。

抬升（纯稀疏，无 rerank/训练/不动 scorer）：
  对每条 M 非空 query、每个 U∩V 词 w：
      Δ(w) = max_{p∈M} ( rank_before(p) − rank_after(p) )
      rank = 1 + #{页严格高于该页}（compute_rank 口径）；top-50 = rank≤50。
      M 页由构造 base_rank>50（seeds-only 未覆盖）。
      稀疏检索线性（score=Σ col），rank_after = rank(base + col_w)，与"把 w
      加进 seeds 重检索"逐位一致（前 40 query 用 retrieve 交叉校验，应 0）。
  分档：
      A  best_rank_after ≤ 50                 （某缺失页被 w 抬进 top-50）
      B  10 ≤ Δ < 跨50 且 best_rank_after>50  （抬升≥10 没进 top-50）
      C  0 < Δ < 10                            （抬升<10）
      D  Δ ≤ 0                                 （无变化或变差）

类型（exp72/exp84 逐字，相对 R=round1_pages 窄池、gold=全 target 页）：
  sig_in  = 金页∩R 的签名并集；sig_out = 金页−R 的签名并集；
  sig_ngr = R 内非金页的签名并集；sig_gold = sig_in∪sig_out。
  evidence-only  w∉sig_gold（对 U 词恒 0，因 U⊆sig_gold）
  shared         w∈sig_gold ∧ w∈sig_ngr（在非金页签名里，双向/歧义）
  bridge         w∈sig_out ∧ w∉sig_ngr（在 R 外金页签名，单向跨页）
  self-fb        w∈sig_in ∧ w∉sig_ngr（在 R 内金页签名，自我强化）

报（三集，训练侧，s42 锚点 ckpt）：
  1. 4×4 表（tier×type），每 query 均值 + 总计
  2. A 档里 bridge / shared / self-fb 各占多少（核心）
  3. A 档词 scorer rank 分布，按类型分（中位/分桶）
  4. |Y_q ∩ A| / |A|，按类型分
自检锚点（应复现 exp85，musique）：M 空 4464 / M 非空 13479 / |U∩V|=0 43 /
|U∩V| 均值 13.66。

判读（预先说定）：
  A 几乎全 bridge → 13.66 虚高，真实可选空间≈bridge 的 ~0.9，scorer 近饱和；
  A 有大量 shared → shared 确实能单独 flip，13.66 分母有意义，假负例成立；
  A ≫ |Y_q| 且 A rank 靠后 → 损失函数值得改。

用法（wqrag conda 环境，需 GPU；Phase A 纯 CPU，Phase B 需 MiniLM+scorer）：
    D:/conda_envs/wqrag/python.exe scripts/exp88_U_lift_by_type.py
    D:/conda_envs/wqrag/python.exe scripts/exp88_U_lift_by_type.py --datasets musique
    D:/conda_envs/wqrag/python.exe scripts/exp88_U_lift_by_type.py --limit 200 --no-scorer
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from termrelay.eval.runner import DATASETS, WQ, _HOTPOT_EPOCH_FALLBACK  # noqa: E402
from termrelay.index.sparse import SparseRetriever  # noqa: E402
from termrelay.select.features import FeatureContext  # noqa: E402
from termrelay.select.scorer import BridgeTermScorer  # noqa: E402

SEED = 42
LABEL_FILES = {
    "musique": WQ / "data/processed/musique/pseudo_labels/"
               "musique_train_prf.jsonl",
    "2wiki": WQ / "data/processed/2wiki/pseudo_labels/2wiki_train_prf.jsonl",
    "hotpotqa": WQ / "data/processed/pseudo_labels/dev_distractor_prf_v3.jsonl",
}
TRAIN_SPLIT = {
    "musique": WQ / "checkpoints/warmstart_exp50_musique/split.json",
    "2wiki": WQ / "checkpoints/warmstart_exp50_2wiki/split.json",
    "hotpotqa": WQ / "checkpoints/warmstart_prf_p39/split.json",
}
TRAIN_LIB = {
    "musique": dict(sparse=str(ROOT / "indexes/musique_train/sparse"),
                    page_keywords=WQ / "data/processed/musique/"
                                   "train_page_keywords.jsonl"),
    "2wiki": dict(sparse=str(ROOT / "indexes/2wiki_train/sparse"),
                  page_keywords=WQ / "data/processed/2wiki/"
                                 "train_page_keywords.jsonl"),
    "hotpotqa": None,
}
TIERS = ("A", "B", "C", "D")
TYPES = ("bridge", "shared", "self-fb", "evidence-only")
REPORT = ROOT / "reports" / "exp88_U_lift_by_type.md"
L: list = []


def p(*a) -> None:
    line = " ".join(str(x) for x in a)
    print(line, flush=True)
    L.append(line)


def pct(num, den) -> float:
    return 100.0 * num / max(den, 1)


def epoch_of(spec: dict, seed: int) -> int:
    if spec["epoch_rule"] == "dev_all":
        jf = spec["metrics_dir"] / f"metrics_s{seed}.jsonl"
        if jf.exists():
            recs = [json.loads(l) for l in open(jf, encoding="utf-8")
                    if l.strip()]
            return int(max(recs, key=lambda r: r["dev_all"])["epoch"])
        return _HOTPOT_EPOCH_FALLBACK[seed]
    mf = Path(spec["ckpt_root"]) / f"metrics_s{seed}.jsonl"
    recs = [json.loads(l) for l in
            mf.read_text(encoding="utf-8").splitlines() if l.strip()]
    return int(np.argmax([x["sel_all10"] for x in recs])) + 1


def load_rows(ds: str):
    train_qids = set(json.loads(TRAIN_SPLIT[ds].read_text(encoding="utf-8"))
                     ["train"])
    rows = []
    with open(LABEL_FILES[ds], encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or "_pl_meta" in line:
                continue
            e = json.loads(line)
            if e["query_id"] in train_qids:
                rows.append(e)
    return rows


def load_pk(path):
    pk = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                e = json.loads(line)
                pk[e["passage_id"]] = list(zip(e["keywords"], e["scores"]))
    return pk


def classify(w, sig_gold, sig_ngr, sig_out) -> str:
    if w not in sig_gold:
        return "evidence-only"
    if w in sig_ngr:
        return "shared"
    if w in sig_out:
        return "bridge"
    return "self-fb"


def run_dataset(ds: str, limit: int | None, do_scorer: bool) -> dict:
    spec = DATASETS[ds]
    lib = TRAIN_LIB[ds]
    sparse_path = lib["sparse"] if lib else spec["sparse"]
    pk_path = lib["page_keywords"] if lib else spec["page_keywords"]
    lib_name = "train 库" if lib else "单库(eval=train)"
    sparse = SparseRetriever.load(sparse_path)
    Mmat = sparse.matrix
    kw_to_id = sparse.keyword_to_id
    N = Mmat.shape[0]
    Vlen = Mmat.shape[1]
    pid2idx = {pid: i for i, pid in enumerate(sparse.passage_ids)}

    pk_pairs = load_pk(pk_path)
    page_kw_sets = {pid: {k for k, _ in v}
                    for pid, v in pk_pairs.items()}
    if "norm" in spec:
        norm = spec["norm"]
    else:
        from termrelay.select.features import NormConstants
        cal = json.loads((Path(spec["ckpt_root"]) / "split.json")
                         .read_text(encoding="utf-8"))["calibration"]
        norm = NormConstants(c_idf=cal["IDF_MAX"], c_kb=cal["KB_CORPUS_MAX"],
                             c_sp=cal["SPARSE_LOG1P_DIV"])

    rows = load_rows(ds)
    if limit is not None:
        rows = rows[:limit]
    p(f"  [{ds}] train 行 {len(rows)}（库={lib_name}，{N} 页）")

    # 词的列贡献：CSR 的 indptr 按**行(页)**索引，取"某词命中的页"须用 CSC
    # （CSC 的 indptr 按列(词)索引）。base = Mmat @ qv 仍走 CSR。
    m_csc = Mmat.tocsc()
    wordcols = {}
    indptr, indices, data = m_csc.indptr, m_csc.indices, m_csc.data
    for w, cid in kw_to_id.items():
        if cid >= m_csc.shape[1]:
            continue     # 词表有但矩阵无列（该词无页命中）→ 加它检索不变
        s, e = indptr[cid], indptr[cid + 1]
        if s < e:
            wordcols[w] = (indices[s:e].copy(), data[s:e].copy())

    n_m_empty = 0
    uiv_sizes, uiv_zero = [], 0
    cnt = {t: {ty: 0 for ty in TYPES} for t in TIERS}
    type_uiv = {ty: 0 for ty in TYPES}     # U∩V 词的类型边际（每 query 均值源）
    A_by_type = {ty: [] for ty in TYPES}   # A 档词的 (best_delta, best_ra, w)
    Y_int_A_by_type = {ty: 0 for ty in TYPES}   # |Y_q ∩ A|，Phase A 可得
    perq = {}                              # qi -> (Vset, [(w,ty)]) A 词
    rankcheck_bad = 0

    for qi, r in enumerate(tqdm(rows, desc=f"{ds}-sparse", mininterval=1.0)):
        Vset = set(r["vocab"])
        seeds = set(r["seed_keywords"])
        Y = [w for w in r["addition_order"] if w not in seeds]
        Yset = set(Y)
        all_gold = set(r["target_passage_ids"])

        # 类型分类的集合（R = round1_pages 窄池，gold = 全 target 页）
        Rset = {pg["pid"] for pg in r.get("round1_pages", [])}
        sig_in, sig_out, sig_ngr = set(), set(), set()
        for g in all_gold:
            tgt = sig_in if g in Rset else sig_out
            tgt |= page_kw_sets.get(g, set())
        for pg in Rset:
            if pg not in all_gold:
                sig_ngr |= page_kw_sets.get(pg, set())
        sig_gold = sig_in | sig_out

        qv = np.zeros(Vlen, dtype=np.float32)
        for kw in seeds:
            if kw in kw_to_id:
                qv[kw_to_id[kw]] = 1.0
        base = Mmat @ qv
        pool = {res.passage_id for res in
                sparse.retrieve(sorted(seeds), top_k=50)}
        M = all_gold - pool
        if not M:
            n_m_empty += 1
            continue
        Mlist = [pg for pg in M if pg in pid2idx]
        base_rank = {pg: int(np.sum(base > base[pid2idx[pg]])) + 1
                     for pg in Mlist}
        if n_m_empty <= 40:
            rmap = {res.passage_id: i + 1 for i, res in
                    enumerate(sparse.retrieve(sorted(seeds), top_k=50))}
            for pg, rk in base_rank.items():
                if rk <= 50 and rmap.get(pg) != rk:
                    rankcheck_bad += 1

        U = set()
        for pg in M:
            U |= page_kw_sets.get(pg, set())
        U_V = [w for w in U if w in Vset]
        uiv_sizes.append(len(U_V))
        uiv_zero += int(len(U_V) == 0)

        A_pairs = []
        if U_V and Mlist:
            base_rank_arr = np.fromiter(
                (base_rank[pg] for pg in Mlist), dtype=np.float64,
                count=len(Mlist))
            midx = [pid2idx[pg] for pg in Mlist]
            for w in U_V:
                ty = classify(w, sig_gold, sig_ngr, sig_out)
                type_uiv[ty] += 1
                col = wordcols.get(w)
                if col is None:
                    best_delta, best_ra = 0, min(base_rank.values())
                else:
                    cols, vals = col
                    s = base.copy()
                    s[cols] += vals
                    ra = np.fromiter((int(np.sum(s > s[j])) + 1
                                      for j in midx),
                                     dtype=np.float64, count=len(midx))
                    delta = base_rank_arr - ra
                    best_delta = int(delta.max())
                    best_ra = int(ra.min())
                if best_ra <= 50:
                    t = "A"
                elif best_delta >= 10:
                    t = "B"
                elif best_delta > 0:
                    t = "C"
                else:
                    t = "D"
                cnt[t][ty] += 1
                if t == "A":
                    A_by_type[ty].append((best_delta, best_ra, w))
                    A_pairs.append((w, ty))
                    if w in Yset:
                        Y_int_A_by_type[ty] += 1
        if A_pairs:
            perq[qi] = (Vset, A_pairs)

    n_m = len(rows) - n_m_empty
    res = {"ds": ds, "n": len(rows), "n_m": n_m, "n_m_empty": n_m_empty,
           "uiv_mean": float(np.mean(uiv_sizes)) if uiv_sizes else 0.0,
           "uiv_zero": uiv_zero, "cnt": cnt, "type_uiv": type_uiv,
           "A_by_type": A_by_type, "Y_int_A_by_type": Y_int_A_by_type,
           "rankcheck_bad": rankcheck_bad, "perq": perq}

    if do_scorer:
        scorer = BridgeTermScorer.from_checkpoint(
            str(Path(spec["ckpt_root"]) / f"s{SEED}"
                / f"ep{epoch_of(spec, SEED)}.pt"),
            legacy_norm=norm)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        scorer.to(device)
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(
            str(WQ / "models" / "all-MiniLM-L6-v2"), device=device)

        def encode(texts, batch_size=4096):
            return model.encode(texts, batch_size=batch_size,
                                convert_to_numpy=True,
                                normalize_embeddings=True,
                                show_progress_bar=False).astype(np.float32)

        q_embs = encode([r["query_text"] for r in rows], batch_size=512)
        all_w = set().union(*[r["vocab"] for r in rows])
        w_list = sorted(all_w)
        w_embs = {w: np.asarray(e, dtype=np.float32)
                  for w, e in zip(w_list, encode(w_list))}
        fctx = FeatureContext(Mmat, pk_pairs, kw_to_id, norm)
        p(f"    [{ds}] scorer 前向（编码 {len(w_list)} 候选词 + "
          f"{len(rows)} query）...")
        A_rank_by_type = {ty: [] for ty in TYPES}
        for qi, r in enumerate(rows):
            if qi not in perq:
                continue
            Vset, A_pairs = perq[qi]
            Vt = list(Vset)
            F = fctx.word_features(Vt, r["round1_pages"], q_embs[qi],
                                   {w: w_embs[w] for w in Vt})
            qt = torch.from_numpy(np.asarray(q_embs[qi])).unsqueeze(0).to(device)
            ct = torch.from_numpy(np.stack([w_embs[w] for w in Vt])
                                  ).unsqueeze(0).to(device)
            wt = torch.from_numpy(F).unsqueeze(0).to(device)
            with torch.no_grad():
                logits = scorer.forward(qt, ct, wt).squeeze(0).cpu().numpy()
            seeds = set(r["seed_keywords"])
            keep = [j for j, w in enumerate(Vt) if w not in seeds]
            order = sorted(keep, key=lambda j: -logits[j])
            rank_of = {Vt[j]: pos + 1 for pos, j in enumerate(order)}
            for w, ty in A_pairs:
                rk = rank_of.get(w)
                if rk is None:
                    continue
                A_rank_by_type[ty].append(rk)
        res["A_rank_by_type"] = A_rank_by_type
    res.pop("perq", None)
    return res


def print_res(res: dict) -> None:
    ds, n_m = res["ds"], res["n_m"]
    tot = sum(sum(v.values()) for v in res["cnt"].values())
    p("")
    p("=" * 92)
    p(f"  [{ds}] train n={res['n']}（M 非空 {n_m}）")
    p("=" * 92)
    p(f"  ── 0. 自检 ──")
    p(f"    M 空: {res['n_m_empty']}（musique 锚 4464）")
    p(f"    M 非空: {n_m}（musique 锚 13479）")
    p(f"    |U∩V|=0: {res['uiv_zero']}（musique 锚 43）")
    p(f"    |U∩V| 均值: {res['uiv_mean']:.2f}（musique 锚 13.66）")
    p(f"    rank 校验不符: {res['rankcheck_bad']}（应 0）")
    p(f"  ── 1. 类型边际（U∩V 词，每 query 均值）──")
    p(f"    " + "  ".join(
        f"{ty}: {res['type_uiv'][ty]/max(n_m,1):.2f}" for ty in TYPES)
      + f"   （Σ={sum(res['type_uiv'].values())/max(n_m,1):.2f}）")
    p(f"  ── 1b. 4×4 表（tier×type；左=词数，右=每 query 均值）──")
    head = "        " + "".join(f"{ty:>18}" for ty in TYPES) + f"{'行合计':>12}"
    p(head)
    for t in TIERS:
        rowsum = sum(res["cnt"][t].values())
        p(f"  {t}  " + "".join(
            f"{res['cnt'][t][ty]:>9} ({res['cnt'][t][ty]/max(n_m,1):5.2f})"
            for ty in TYPES) + f"{rowsum:>12}")
    p(f"  {'列合计':<8}" + "".join(
        f"{sum(res['cnt'][t][ty] for t in TIERS):>18}" for ty in TYPES)
      + f"{tot:>12}")
    p(f"  ── 2. A 档里各类型（核心）──")
    a_tot = sum(len(v) for v in res["A_by_type"].values())
    p(f"    A 档总词数 {a_tot}（每 query 均值 {a_tot/max(n_m,1):.2f}）")
    for ty in TYPES:
        p(f"    A-{ty:<13}: {len(res['A_by_type'][ty]):>6}"
          f"（占 A 档 {pct(len(res['A_by_type'][ty]), a_tot):5.1f}%）")
    bd = np.array([d for ty in TYPES for (d, _, _) in res["A_by_type"][ty]]) \
        if a_tot else np.array([])
    if a_tot:
        p(f"    A 档 best_Δ: 中位 {np.median(bd):.0f} / p90 "
          f"{np.percentile(bd, 90):.0f} / max {bd.max()}")
    p(f"  ── 3. A 档词 scorer rank（按类型）──")
    if "A_rank_by_type" in res:
        for ty in TYPES:
            rb = np.array(res["A_rank_by_type"][ty])
            if len(rb) == 0:
                p(f"    {ty:<13}: 无 A 档词")
                continue
            bk = {"≤5": 0, "6-10": 0, "11-20": 0, "21-50": 0, ">50": 0}
            for x in rb:
                if x <= 5:
                    bk["≤5"] += 1
                elif x <= 10:
                    bk["6-10"] += 1
                elif x <= 20:
                    bk["11-20"] += 1
                elif x <= 50:
                    bk["21-50"] += 1
                else:
                    bk[">50"] += 1
            p(f"    {ty:<13}: n={len(rb):>5}  p50 {np.median(rb):.0f} / "
              f"p90 {np.percentile(rb, 90):.0f} | "
              + " ".join(f"{k}{v}" for k, v in bk.items()))
        p(f"    （对照 exp85 U∩V 全词 rank p50=48）")
    else:
        p(f"    跳过（--no-scorer）。")
    p(f"  ── 4. |Y_q ∩ A| / |A|（按类型，贪心标签覆盖；Phase A 可得）──")
    for ty in TYPES:
        a_t = len(res["A_by_type"][ty])
        yint = res["Y_int_A_by_type"][ty]
        p(f"    {ty:<13}: {yint}/{a_t} = {pct(yint, a_t):5.1f}%")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="musique,2wiki,hotpotqa")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-scorer", action="store_true")
    args = ap.parse_args()
    p("=" * 92)
    p("  exp88 —— U 词的实际抬升力，按 exp72 类型分层（零重训，纯稀疏+scorer）")
    p("  Δ(w)=max_p rank_before−rank_after；A=某缺失页被 w 抬进 top-50")
    p("  类型: bridge(单向跨页)/shared(非金页签名)/self-fb(R内金页)/ev-only")
    p("=" * 92)
    for ds in args.datasets.split(","):
        print_res(run_dataset(ds, args.limit, do_scorer=not args.no_scorer))
    p("")
    p("── 判读（预先说定）──")
    p("  A 几乎全 bridge → 13.66 虚高，真实可选空间≈bridge，scorer 近饱和；")
    p("  A 有大量 shared → shared 能单独 flip，13.66 分母有意义，假负例成立；")
    p("  A ≫ |Y_q| 且 A rank 靠后 → 损失函数值得改。")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    p(f"\n  报告 → {REPORT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
