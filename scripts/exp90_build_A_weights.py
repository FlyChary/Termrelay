"""exp90 step 1 —— 生成 A 档加权 sidecar（零重训，纯稀疏 Phase A）。

对每条 MuSiQue 训练 query，按 **exp88 逐字机制**（同一 `classify`、线性
rank、tier 定义；同一 TRAIN_LIB：musique_train 稀疏库 + train_page_keywords）算：
  - 每个 `U∩V∩vocab` 词：best_Δ / tier（A/B/C/D）/ type；
  - 每个 `addition_order` 词：type。
写 sidecar `musique_train_prf_Aweights.jsonl`：`query_id → {term → {type,
best_delta, tier}}`（只存 `addition_order ∪ A档词(∖seeds)`）。权重公式（W1/W2）
不在此，放训练脚本；sidecar 只存原始 (type, best_delta, tier)，可复现。

自检锚点（应逐位复现 exp88 musique）：
  M 空 4464 / M 非空 13479 / |U∩V| 均值 13.66 / rank 校验 0；
  A 计数（∖seed guard）bridge 6731 / shared 39663 / self-fb 18998。
另报 M 非空 query 的 mean |A∖addition_order|（任务书 2.28–3.89）与
mean |A∖seeds|。

用法（wqrag conda 环境，纯 CPU ~2-3 min）：
    D:/conda_envs/wqrag/python.exe scripts/exp90_build_A_weights.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from termrelay.index.sparse import SparseRetriever  # noqa: E402

WQ = ROOT                                          # 本地布局（wqrag 旧目录已退役）
LABEL = WQ / "data/processed/musique/pseudo_labels/musique_train_prf.jsonl"
SPLIT = WQ / "checkpoints/warmstart_exp50_musique/split.json"
TRAIN_LIB = dict(sparse=str(ROOT / "indexes/musique_train/sparse"),
                 page_keywords=WQ / "data/processed/musique/"
                                "train_page_keywords.jsonl")
SIDE_CAR = WQ / "data/processed/musique/pseudo_labels/" \
           "musique_train_prf_Aweights.jsonl"
TIERS = ("A", "B", "C", "D")
TYPES = ("bridge", "shared", "self-fb", "evidence-only")
L: list = []


def p(*a) -> None:
    line = " ".join(str(x) for x in a)
    print(line, flush=True)
    L.append(line)


def load_rows():
    train_qids = set(json.loads(SPLIT.read_text(encoding="utf-8"))["train"])
    rows = []
    with open(LABEL, encoding="utf-8") as f:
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


def run(limit: int | None) -> dict:
    sparse = SparseRetriever.load(TRAIN_LIB["sparse"])
    Mmat = sparse.matrix
    kw_to_id = sparse.keyword_to_id
    Vlen = Mmat.shape[1]
    pid2idx = {pid: i for i, pid in enumerate(sparse.passage_ids)}
    page_kw_sets = {pid: {k for k, _ in v}
                    for pid, v in load_pk(TRAIN_LIB["page_keywords"]).items()}

    rows = load_rows()
    if limit is not None:
        rows = rows[:limit]
    p(f"  train 行 {len(rows)}（库 {Mmat.shape[0]} 页）")

    # 词的列贡献：CSR 按行(页)索引，取"某词命中的页"须用 CSC（indptr 按列索引）。
    m_csc = Mmat.tocsc()
    wordcols = {}
    indptr, indices, data = m_csc.indptr, m_csc.indices, m_csc.data
    for w, cid in kw_to_id.items():
        if cid >= m_csc.shape[1]:
            continue
        s, e = indptr[cid], indptr[cid + 1]
        if s < e:
            wordcols[w] = (indices[s:e].copy(), data[s:e].copy())

    n_m_empty = 0
    uiv_sizes, uiv_zero = [], 0
    A_by_type_noguard = {ty: 0 for ty in TYPES}   # 自检（exp88 口径，含 seed）
    A_by_type_guard = {ty: 0 for ty in TYPES}     # sidecar 实际入集（∖seeds）
    a_unlabeled = []                               # M 非空：|A∖addition_order|
    a_nonseed = []                                 # M 非空：|A∖seeds|
    rankcheck_bad = 0
    sidecar = {}                                   # query_id → {term → info}

    for r in tqdm(rows, desc="A-weights", mininterval=1.0):
        qid = r["query_id"]
        Vset = set(r["vocab"])
        seeds = set(r["seed_keywords"])
        add_list = [w for w in r["addition_order"] if w not in seeds]
        add_set = set(add_list)
        all_gold = set(r["target_passage_ids"])

        # 类型集合（R = round1_pages 窄池，gold = 全 target）
        Rset = {pg["pid"] for pg in r.get("round1_pages", [])}
        sig_in, sig_out, sig_ngr = set(), set(), set()
        for g in all_gold:
            tgt = sig_in if g in Rset else sig_out
            tgt |= page_kw_sets.get(g, set())
        for pg in Rset:
            if pg not in all_gold:
                sig_ngr |= page_kw_sets.get(pg, set())
        sig_gold = sig_in | sig_out

        out: dict = {}
        # 贪心词：type（W1 用；W2 若无 A 抬升 → 权重 0）。seed 已在 add_list 外。
        for w in add_list:
            out[w] = {"type": classify(w, sig_gold, sig_ngr, sig_out),
                      "best_delta": 0, "tier": None}

        # base + M（seeds-only top-50；exp88/89 同口径）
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
            if out:
                sidecar[qid] = out
            continue

        Mlist = [pg for pg in M if pg in pid2idx]
        base_rank = {pg: int(np.sum(base > base[pid2idx[pg]])) + 1
                     for pg in Mlist}
        if len(uiv_sizes) + n_m_empty <= 40:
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

        A_noguard, A_nonseed = 0, 0
        if U_V and Mlist:
            base_rank_arr = np.fromiter(
                (base_rank[pg] for pg in Mlist), dtype=np.float64,
                count=len(Mlist))
            midx = [pid2idx[pg] for pg in Mlist]
            for w in U_V:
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
                    best_delta = int((base_rank_arr - ra).max())
                    best_ra = int(ra.min())
                if best_ra <= 50:
                    t = "A"
                elif best_delta >= 10:
                    t = "B"
                elif best_delta > 0:
                    t = "C"
                else:
                    t = "D"
                if t != "A":
                    continue
                ty = classify(w, sig_gold, sig_ngr, sig_out)
                A_by_type_noguard[ty] += 1
                A_noguard += 1
                if w in seeds:          # seed：加它是 no-op（∖S，不入 sidecar）
                    continue
                A_by_type_guard[ty] += 1
                A_nonseed += 1
                out[w] = {"type": ty, "best_delta": best_delta, "tier": "A"}
        a_unlabeled.append(A_noguard - len(add_set & set(out)))
        a_nonseed.append(A_nonseed)
        if out:
            sidecar[qid] = out

    n_m = len(rows) - n_m_empty
    with open(SIDE_CAR, "w", encoding="utf-8") as f:
        for qid, terms in sidecar.items():
            f.write(json.dumps({"query_id": qid, "terms": terms},
                               ensure_ascii=False) + "\n")

    return {"n": len(rows), "n_m": n_m, "n_m_empty": n_m_empty,
            "uiv_mean": float(np.mean(uiv_sizes)) if uiv_sizes else 0.0,
            "uiv_zero": uiv_zero, "rankcheck_bad": rankcheck_bad,
            "A_noguard": A_by_type_noguard, "A_guard": A_by_type_guard,
            "mean_a_unlabeled": float(np.mean(a_unlabeled)) if a_unlabeled else 0.0,
            "mean_a_nonseed": float(np.mean(a_nonseed)) if a_nonseed else 0.0,
            "n_sidecar": len(sidecar)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    p("=" * 90)
    p("  exp90 step1 —— A 档加权 sidecar（纯稀疏 Phase A，逐字 exp88 机制）")
    p("=" * 90)
    res = run(args.limit)
    p("")
    p("  ── 自检（应逐位复现 exp88 musique）──")
    p(f"    M 空: {res['n_m_empty']}（锚 4464）   M 非空: {res['n_m']}（锚 13479）")
    p(f"    |U∩V| 均值: {res['uiv_mean']:.2f}（锚 13.66）  |U∩V|=0: {res['uiv_zero']}（锚 43）")
    p(f"    rank 校验不符: {res['rankcheck_bad']}（应 0）")
    p(f"    A 计数（∖seed guard，exp88 口径）: "
      + "  ".join(f"{ty} {res['A_noguard'][ty]}" for ty in TYPES)
      + f"（锚 bridge 6731 / shared 39663 / self-fb 18998）")
    p(f"    A 计数（∖seeds，sidecar 实际入集）: "
      + "  ".join(f"{ty} {res['A_guard'][ty]}" for ty in TYPES))
    p(f"  ── 规模 ──")
    p(f"    M 非空 query: mean |A∖addition_order| = {res['mean_a_unlabeled']:.2f}"
      f"（任务书 2.28–3.89）   mean |A∖seeds| = {res['mean_a_nonseed']:.2f}")
    p(f"    sidecar 行数（有信号 query）: {res['n_sidecar']}")
    p(f"\n  写入 → {SIDE_CAR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
