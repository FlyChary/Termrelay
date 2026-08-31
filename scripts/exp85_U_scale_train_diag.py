"""exp85 —— 真实抬升类 U 的规模（训练侧，三集，s42 ckpt）。

背景：exp84 证明选词通道的真实抬升类 U = "缺失 gold 页签名里的词"
（shared/self-feedback/bridge 三类之和），exp74 的 bridge 定义只是它的
最窄子集。本诊断回答"值不值得用 U 软标签改损失"：

  对每条训练 query（标签文件行，train split）：
    V = 该行 vocab（训练候选表，round-1 签名并集）
    Y_q = addition_order（贪心净加词 = 现 target 正例，中位 1 个）
    M = gold − sparse(seeds, top-50)          （seeds-only 池未覆盖的 gold）
    U = ∪_{p∈M} sig(p)                        （M 空 → 该 query 不计 U 统计）

⚠ 库口径（首跑教训，_probe_pid_space.py 坐实）：xdata 标签在**训练侧库**
生成（musique 84,559 页 vs eval 21,100；训练 target 仅 8.6% 在 eval 库）→
M/U/特征全部必须用训练侧库（train_page_keywords + E:/wqrag_indices/
{ds}_train/sparse），与训练 dataset 的 FeatureContext 同库；hotpot 单库。
首跑的 musique/2wiki 数（eval 库）全部作废。

报（训练侧，三集）：
  1. |U ∩ V| 分布（均值/中位/p10/p90/max；M 空 query 占比；
     U∩V=0 的 query 数 = 候选表里根本没有抬升词 → 候选生成缺口）
  2. scorer top-5（非种子 logit 降序前 5）里 U 词数：均值 +
     "≥1 个 U 词"的 query 比例；|top5 ∩ U| / |U ∩ V|（有效命中率）
  3. 假负例规模：|Y_q ∩ U| / |Y_q|（贪心标签里多少真的是抬升词）；
     |U ∩ V| − |{Y_q ∪ seeds} ∩ U| = 可行但未被标记（且非 seed）的 U 词数
  4. U∩V 词在 scorer 非种子 rank 的分布（p50/p75/p90 + 分桶）
     —— 对照 exp74 bridge rank 9/13/20（hotpot/2wiki/musique）

判读（预先说定）：
  - |U∩V| 均值 ≫ 1-2 且 top-5 命中率低 → 排序/损失有空间，U 软标签值得试
  - |U∩V| ≈ 1-2 → scorer 接近饱和，瓶颈在候选生成
  - |Y_q| ≪ |U∩V| → 假负例严重

特征与训练逐位同：FeatureContext + 落盘 round1_pages（K_ROUND1=10 构造）；
scorer = 各集 s42 锚点 ckpt（hotpot p77 / xdata exp50，argmax 选点同
EvalRunner）。无 BGE、无 dense（round1 用落盘）、无重训。

用法（wqrag conda 环境，需 GPU；~20-40 min）：
    D:/conda_envs/wqrag/python.exe scripts/exp85_U_scale_train_diag.py
    D:/conda_envs/wqrag/python.exe scripts/exp85_U_scale_train_diag.py --datasets musique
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
# 三集同口径（exp50/在产标签，77_train_xdata.py 约定）：
#   V = round-1 签名并集 ∩ 训练词表（行内 vocab，~270-380 词）
# ⚠ 勿用 *_vocab2.jsonl（vocab2 实验变体：~50 词受限表，exp85 首跑误用，
#   musique 91% 零 U 系其口径产物，作废）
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
# 库口径（exp85 首跑教训，探针 _probe_pid_space.py 坐实）：xdata 标签在
# **训练侧库**上生成（musique train 库 84,559 页 vs eval 21,100；训练
# target/round1 页 100% 在 train 库、仅 8.6% 在 eval 库）→ M/U/特征必须
# 用训练侧库，与训练 dataset 的 FeatureContext 同库。hotpot 单库（train=
# eval），直接用 eval 侧。
TRAIN_LIB = {
    "musique": dict(sparse="E:/wqrag_indices/musique_train/sparse",
                    page_keywords=WQ / "data/processed/musique/"
                                   "train_page_keywords.jsonl"),
    "2wiki": dict(sparse="E:/wqrag_indices/2wiki_train/sparse",
                  page_keywords=WQ / "data/processed/2wiki/"
                                 "train_page_keywords.jsonl"),
    "hotpotqa": None,   # 单库，用 DATASETS 的 eval 侧
}
REPORT = ROOT / "reports" / "exp85_U_scale_train_diag.md"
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
    """标签行 ∩ train split（行序 = 文件序）。"""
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


def run_dataset(ds: str) -> dict:
    spec = DATASETS[ds]
    lib = TRAIN_LIB[ds]
    sparse_path = lib["sparse"] if lib else spec["sparse"]
    pk_path = lib["page_keywords"] if lib else spec["page_keywords"]
    lib_name = "train 库" if lib else "单库(eval=train)"
    sparse = SparseRetriever.load(sparse_path)
    page_keywords = {}
    with open(pk_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                e = json.loads(line)
                page_keywords[e["passage_id"]] = list(
                    zip(e["keywords"], e["scores"]))
    page_kw_sets = {pid: {k for k, _ in v}
                    for pid, v in page_keywords.items()}
    if "norm" in spec:
        norm = spec["norm"]
    else:
        from termrelay.select.features import NormConstants
        cal = json.loads((Path(spec["ckpt_root"]) / "split.json")
                         .read_text(encoding="utf-8"))["calibration"]
        norm = NormConstants(c_idf=cal["IDF_MAX"], c_kb=cal["KB_CORPUS_MAX"],
                             c_sp=cal["SPARSE_LOG1P_DIV"])
    ep = epoch_of(spec, SEED)
    scorer = BridgeTermScorer.from_checkpoint(
        str(Path(spec["ckpt_root"]) / f"s{SEED}" / f"ep{ep}.pt"),
        legacy_norm=norm)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    scorer.to(device)

    rows = load_rows(ds)
    p(f"  [{ds}] train 行 {len(rows)}（ckpt s{SEED}/ep{ep}；"
      f"库 = {lib_name}，{len(page_keywords)} 页）")

    # 编码：query + 全部候选词（一次批量）
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(
        str(WQ / "models" / "all-MiniLM-L6-v2"), device=device)

    def encode(texts, batch_size=4096):
        return model.encode(texts, batch_size=batch_size,
                            convert_to_numpy=True, normalize_embeddings=True,
                            show_progress_bar=False).astype(np.float32)

    q_embs = encode([r["query_text"] for r in rows], batch_size=512)
    all_w = set().union(*[set(r["vocab"]) for r in rows])
    w_list = sorted(all_w)
    w_embs = {w: np.asarray(e, dtype=np.float32)
              for w, e in zip(w_list, encode(w_list))}
    p(f"    query {len(rows)} / 候选词词表 {len(w_list)} 编码完成")

    fctx = FeatureContext(sparse.matrix, page_keywords,
                          sparse.keyword_to_id, norm)
    kw_to_id = sparse.keyword_to_id

    # 累积
    u_v_sizes, top5_u, y_int_u, y_sizes = [], [], [], []
    unlab_u, u_v_zero = [], 0
    n_m_empty = 0
    u_rank, n_rankable = [], 0
    top5_u_q_ge1 = 0
    bucket = {b: 0 for b in ("≤5", "6-10", "11-20", "21-50", ">50")}
    # 歧义拆分：|U∩V|=0 的来源
    u_empty_q = 0            # M 非空但 U=∅（缺失 gold 无签名 = 数据缺口）
    u_sizes, u_seed_cnt = [], []   # |U| 原始大小；U 里是 seed 的词数
    u_no_sig_pids = 0        # 缺失 gold 中无签名的 pid 数

    for i, r in enumerate(tqdm(rows, desc=ds, mininterval=1.0)):
        V = r["vocab"]
        seeds = set(r["seed_keywords"])
        Y = [w for w in r["addition_order"] if w not in seeds]
        gold = set(r["target_passage_ids"])

        # M = gold − sparse(seeds, top-50)
        pool_s = {x.passage_id for x in
                  sparse.retrieve(sorted(seeds), top_k=50)}
        M = gold - pool_s
        if not M:
            n_m_empty += 1
            continue
        U = set()
        for pg in M:
            sig = page_kw_sets.get(pg, set())
            if not sig:
                u_no_sig_pids += 1     # 缺失 gold 无签名（数据缺口）
            U |= sig
        u_sizes.append(len(U))
        u_seed_cnt.append(len(U & seeds))
        if not U:
            u_empty_q += 1
        U_V = [w for w in U if w in set(V)]
        u_v_sizes.append(len(U_V))
        if not U_V:
            u_v_zero += 1

        # 3. 贪心标签 vs U
        yu = [w for w in Y if w in U]
        y_int_u.append(len(yu) / len(Y) if Y else 0.0)
        y_sizes.append(len(Y))
        labeled_or_seed = set(Y) | seeds
        unlab_u.append(sum(1 for w in U_V if w not in labeled_or_seed))

        # scorer 前向（特征与训练逐位同：落盘 round1_pages）
        Vt = list(V)
        F = fctx.word_features(Vt, r["round1_pages"], q_embs[i],
                               {w: w_embs[w] for w in Vt})
        qt = torch.from_numpy(np.asarray(q_embs[i])).unsqueeze(0).to(device)
        ct = torch.from_numpy(np.stack([w_embs[w] for w in Vt])
                              ).unsqueeze(0).to(device)
        wt = torch.from_numpy(F).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = scorer.forward(qt, ct, wt).squeeze(0).cpu().numpy()
        keep = [j for j, w in enumerate(Vt) if w not in seeds]
        order = sorted(keep, key=lambda j: -logits[j])
        rank_of = {}
        for pos, j in enumerate(order):
            rank_of[Vt[j]] = pos + 1
        top5 = [Vt[j] for j in order[:5]]
        tu = sum(1 for w in top5 if w in U)
        top5_u.append(tu / len(U_V) if U_V else 0.0)
        top5_u_q_ge1 += int(tu > 0)
        for w in U_V:
            rk = rank_of.get(w)
            if rk is None:
                continue     # U 词恰是 seed（强制进选、无 rank）
            u_rank.append(rk)
            n_rankable += 1
            if rk <= 5:
                bucket["≤5"] += 1
            elif rk <= 10:
                bucket["6-10"] += 1
            elif rk <= 20:
                bucket["11-20"] += 1
            elif rk <= 50:
                bucket["21-50"] += 1
            else:
                bucket[">50"] += 1

    n = len(rows)
    n_m = n - n_m_empty
    uv = np.array(u_v_sizes)
    p("")
    p("=" * 92)
    p(f"  [{ds}] train n={n}（M 空/ seeds-only 已全覆盖 {n_m_empty}"
      f" = {pct(n_m_empty, n):.1f}%；以下 U 统计基于 M 非空 {n_m} 条）")
    p("=" * 92)
    us = np.array(u_sizes)
    p(f"  ── 1. |U ∩ V| 分布（候选表里的真实抬升词数）──")
    p(f"    均值 {uv.mean():.2f} / 中位 {np.median(uv):.0f} / "
      f"p10 {np.percentile(uv, 10):.0f} / p90 {np.percentile(uv, 90):.0f}"
      f" / max {uv.max()}")
    p(f"    |U|（缺失 gold 签名并集，未与 V 交）: 均值 {us.mean():.2f} / "
      f"中位 {np.median(us):.0f} / p90 {np.percentile(us, 90):.0f} / "
      f"max {us.max()}；U 里是 seed 的词: 均值 {np.mean(u_seed_cnt):.2f}")
    p(f"    |U∩V|=0: {u_v_zero}/{n_m} = {pct(u_v_zero, n_m):.1f}%"
      f"　拆分 → U 本身为空（数据缺口）{u_empty_q} / U 非空但∩V 空"
      f"（候选生成缺口）{u_v_zero - u_empty_q}"
      f"　[无签名缺失 gold pid: {u_no_sig_pids}]")
    p(f"  ── 2. scorer top-5 的 U 命中（M 非空 query）──")
    p(f"    至少选中 1 个 U 词: {top5_u_q_ge1}/{n_m} = "
      f"{pct(top5_u_q_ge1, n_m):.1f}%")
    p(f"    |top5 ∩ U| / |U∩V|（有效命中率）: 均值 "
      f"{np.mean(top5_u):.3f}")
    p(f"  ── 3. 假负例规模（贪心标签 Y_q = addition_order）──")
    p(f"    |Y_q| 均值 {np.mean(y_sizes):.2f}（M 非空 query）")
    p(f"    |Y_q ∩ U| / |Y_q|: 均值 {np.mean(y_int_u):.3f}"
      f"（贪心标签里真正是抬升词的比例）")
    p(f"    可行但未标记的 U 词（非 seed、非 Y_q）: 均值 "
      f"{np.mean(unlab_u):.2f} / query")
    if u_rank:
        rb = np.array(u_rank)
        p(f"  ── 4. U∩V 词在 scorer 非种子 rank 的分布（n={len(rb)}）──")
        p(f"    p50 {np.median(rb):.0f} / p75 {np.percentile(rb, 75):.0f}"
          f" / p90 {np.percentile(rb, 90):.0f}   "
          f"（对照 exp74 bridge rank: 9/13/20）")
        parts = " / ".join(f"{k} {v}" for k, v in bucket.items())
        p(f"    分桶: {parts}")
    return {"ds": ds, "n": n, "n_m": n_m}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="hotpotqa,2wiki,musique")
    args = ap.parse_args()
    p("=" * 92)
    p("  exp85 —— 真实抬升类 U 的规模（训练侧，s42 锚点 ckpt）")
    p("=" * 92)
    for ds in args.datasets.split(","):
        run_dataset(ds)
    p("")
    p("── 判读（预先说定）──")
    p("  |U∩V| 均值 ≫ 1-2 且 top-5 命中率低 → 排序/损失有空间，U 软标签值得试；")
    p("  |U∩V| ≈ 1-2 → scorer 接近饱和，瓶颈在候选生成；")
    p("  |Y_q| ≪ |U∩V| → 假负例严重。")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    p(f"\n  报告 → {REPORT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
