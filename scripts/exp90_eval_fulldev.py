"""exp90 step 3 —— 全量 dev 评测 + A 档词 rank 诊断（三臂：基线 / W1 / W2）。

评测（MuSiQue 全量 dev 2417，两档 S/D，三种子 42/43/44，三臂）：
  管线与 step3 锚点逐字同（EvalRunner）：Round1(50/50) → scorer.select(k=5)
  → ChannelAPool(P_S=σ45∪h5 / P_D=σ50∪h50) → NewOnly qexp → BGE rerank
  → All@10 / All@5。三臂唯一变量 = scorer（软标签），Round1/池/qexp/rerank
  配方共享。
    baseline = checkpoints/warmstart_exp50_musique（存量，不重训）
    w1 / w2   = outputs/train_musique_{v}/s{S}/ep{e}.pt（argmax sel_all10 选点）

  硬闸①：baseline D+qexp All@10 三种子 mean = 35.4±0.5（ablation_axb
  REF_CELLS cell 11）。不达标 → 训练/评测管线漂移，先停，Δ 不可解读。

诊断（机制最直接受影响的量；train 行，s42，排序口径逐字 exp88）：
  A 档词读 step1 sidecar（= 训练实际标了的 tier-A 非种子词，与 exp88 Phase A
  同集合），用**该臂 scorer** 对 query vocab 打分、非种子降序排名，报 A 词
  p50/p90 按类型分。硬闸②：baseline 臂复现 exp88（shared≈36 / bridge≈2-4）。
  判读：shared 前移 + bridge 仍 2-4 → 机制生效、质量未稀释；
       shared 前移但 bridge 退化 → 质量被稀释，权重要调。
  口径注：诊断在**训练侧**（A 档判定用训练 gold，评估集不参与），与主指标
  （dev）不同源，仅用于"机制是否生效"的对照，不进 All@K 判读。

top-5 类型构成：全量 dev 上各臂 select(k=5) 的词按 exp72 类型计数
（bridge/shared/self-fb/其它；R=运行时 Round1 页），看质量是否被稀释。

选点纪律：W1/W2 的 epoch 只从**训练侧** 10% dev 的 sel_all10 argmax 取
（outputs/train_musique_{v}/metrics_s{S}.jsonl）；本脚本读评估集**仅**为报
All@K / 诊断，不回调任何超参。

BGE 服务需在线（--no-rerank 可只跑 rank/top5 诊断 + 池覆盖，跳过 All@K）。
用法（wqrag conda 环境，需 GPU）：
    D:/conda_envs/wqrag/python.exe scripts/exp90_eval_fulldev.py
    D:/conda_envs/wqrag/python.exe scripts/exp90_eval_fulldev.py --arms baseline,w1
    D:/conda_envs/wqrag/python.exe scripts/exp90_eval_fulldev.py --diag-only
"""
from __future__ import annotations

import argparse
import json
import sys
import time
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

from termrelay.eval.runner import WQ, EvalRunner  # noqa: E402
from termrelay.eval.stats import paired_diff_ci  # noqa: E402
from termrelay.pool.channel_a import ChannelAPool  # noqa: E402
from termrelay.query.expansion import NewOnly  # noqa: E402
from termrelay.retrieve.candidates import HybridCandidateGenerator  # noqa: E402
from termrelay.select.features import FeatureContext  # noqa: E402
from termrelay.select.scorer import BridgeTermScorer  # noqa: E402
from termrelay.train.loop import selected_epoch  # noqa: E402

SEEDS = (42, 43, 44)
DIAG_SEED = 42
BASE_CKPT_ROOT = WQ / "checkpoints" / "warmstart_exp50_musique"
WCKPT_ROOT = {"w1": ROOT / "outputs" / "train_musique_w1",
              "w2": ROOT / "outputs" / "train_musique_w2"}
LABEL = WQ / "data/processed/musique/pseudo_labels/musique_train_prf.jsonl"
SPLIT = BASE_CKPT_ROOT / "split.json"
TYPES = ("bridge", "shared", "self-fb")
ANCHOR_D_QEXP = 35.4
ANCHOR_TOL = 0.5
REPORT = ROOT / "reports" / "exp90_weighted_soft_labels_musique.md"
L: list = []


def p(*a) -> None:
    line = " ".join(str(x) for x in a)
    print(line, flush=True)
    L.append(line)


def load_train_rows() -> list:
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


def _sig_sets(gold_pids, Rset, page_keywords):
    """(sig_gold, sig_ngr, sig_out)：exp72/exp88 逐字（R 窄池，gold=全 target）。"""
    sig_in, sig_out, sig_ngr = set(), set(), set()
    for g in gold_pids:
        kw = {k for k, _ in page_keywords.get(g, [])}
        if g in Rset:
            sig_in |= kw
        else:
            sig_out |= kw
    for pg in Rset:
        if pg not in gold_pids:
            sig_ngr |= {k for k, _ in page_keywords.get(pg, [])}
    return sig_in | sig_out, sig_ngr, sig_out


def type_of(w, sig_gold, sig_ngr, sig_out) -> str:
    """top-5 类型计数：三类之一，或 'other'（不属任何 gold 页签名）。"""
    if w not in sig_gold:
        return "other"
    if w in sig_ngr:
        return "shared"
    if w in sig_out:
        return "bridge"
    return "self-fb"


# ----------------------------------------------------------------------
# 诊断：A 档词读 step1 sidecar（训练实际标了的词），逐臂 scorer 排名
# ----------------------------------------------------------------------
SIDE_CAR = WQ / "data/processed/musique/pseudo_labels/" \
           "musique_train_prf_Aweights.jsonl"


def load_sidecar_a(sidecar_path: Path, rows: list) -> dict:
    """sidecar → qid → {"V": list, "A": [(w,type)], "row": row}。

    A 词 = step1 sidecar 的 tier-A 非种子词（= 训练实际进 Y' 的 A 档词）。
    词集与 exp88 Phase A 一致（同 classify/tier/seed guard），故基线臂的
    rank 应复现 exp88（shared≈36 / bridge≈2-4 / self-fb≈102）。比现算 Phase A
    少一步纯稀疏检索，且"诊断的词 == 训练改的词"，口径更贴合任务。
    """
    if not sidecar_path.exists():
        raise SystemExit(
            f"FATAL: sidecar 不存在（{sidecar_path}）——先跑 exp90_build_A_weights.py")
    rows_by_qid = {r["query_id"]: r for r in rows}
    out: dict = {}
    with open(sidecar_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            e = json.loads(line)
            qid, terms = e["query_id"], e["terms"]
            row = rows_by_qid.get(qid)
            if row is None:
                continue
            A_pairs = [(w, info.get("type", "evidence-only"))
                       for w, info in terms.items()
                       if info.get("tier") == "A"]
            if A_pairs:
                out[qid] = {"V": list(row["vocab"]), "A": A_pairs, "row": row}
    return out


def diag_a_ranks(scorer: BridgeTermScorer, runner: EvalRunner,
                 sideA: dict, limit: int | None) -> dict:
    """该臂 scorer 对 A 档词排名（exp88 Phase B 排序口径：候选=整 vocab V）。

    六维特征用行内 round1_pages；非种子降序排名；报 A 词 p50/p90 按类型。
    基线臂应复现 exp88（shared≈36 / bridge≈2-4 / self-fb≈102）。
    """
    fctx = FeatureContext(runner.sparse.matrix, runner.page_keywords,
                          runner.sparse.keyword_to_id, scorer.norm_constants)
    device = runner.device
    items = list(sideA.items())
    if limit is not None:
        items = items[:limit]

    qids = [k for k, _ in items]
    rows = {k: info["row"] for k, info in items.items()}
    V_all = sorted({w for _, info in items for w in info["V"]})
    w_emb = {w: np.asarray(e, dtype=np.float32)
             for w, e in zip(V_all, runner.encode(V_all, batch_size=4096))}
    q_emb = {qid: np.asarray(e, dtype=np.float32)
             for qid, e in zip(qids, runner.encode(
                 [rows[qid]["query_text"] for qid in qids], batch_size=512))}

    A_rank: dict = {}
    n_scored = 0
    for qid in tqdm(qids, desc=f"arank/{scorer._arm}", mininterval=1.0):
        row, Vt = rows[qid], sideA[qid]["V"]
        F = fctx.word_features(Vt, row.get("round1_pages", []),
                               q_emb[qid], {w: w_emb[w] for w in Vt})
        ct = torch.from_numpy(np.stack([w_emb[w] for w in Vt])) \
            .unsqueeze(0).to(device)
        qt = torch.from_numpy(q_emb[qid]).unsqueeze(0).to(device)
        wt = torch.from_numpy(F).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = scorer.forward(qt, ct, wt).squeeze(0).cpu().numpy()
        seeds = set(row["seed_keywords"])
        keep = [j for j, w in enumerate(Vt) if w not in seeds]
        order = sorted(keep, key=lambda j: -logits[j])
        rank_of = {Vt[j]: pos + 1 for pos, j in enumerate(order)}
        for w, ty in sideA[qid]["A"]:
            rk = rank_of.get(w)
            if rk is not None:
                A_rank.setdefault(ty, []).append(rk)
                n_scored += 1
    return {"n_scored": n_scored, "A_rank": A_rank}


# ----------------------------------------------------------------------
# scorer 载入（三臂统一接口）
# ----------------------------------------------------------------------
def load_arm_scorer(runner: EvalRunner, arm: str, seed: int):
    if arm == "baseline":
        return runner.load_scorer(seed)
    root = WCKPT_ROOT[arm]
    mf = root / f"metrics_s{seed}.jsonl"
    if not mf.exists():
        raise SystemExit(
            f"FATAL: {arm} s{seed} 训练未完成（缺 {mf}）——先跑 "
            "exp90_train_weighted.py")
    ep = selected_epoch(mf, "sel_all10")
    scorer = BridgeTermScorer.from_checkpoint(
        str(root / f"s{seed}" / f"ep{ep}.pt")).to(runner.device)
    runner._ensure_model()
    cand_gen = HybridCandidateGenerator(
        dense_page_index=runner.dense, sparse_retriever=runner.sparse,
        page_keywords=runner.page_keywords, sbert_model=runner._model,
        preprocessor=runner.preprocessor, top_k_dense=50, top_k_sparse=50)
    scorer.attach(candidate_builder=cand_gen, sparse=runner.sparse,
                  page_keywords=runner.page_keywords, encode=runner.encode,
                  device=runner.device, max_candidates=100)
    return scorer, ep


# ----------------------------------------------------------------------
# 主评测：三臂 × 3 种子 × 两档（Round1/池共享，唯一变量 = scorer）
# ----------------------------------------------------------------------
def run_eval(runner: EvalRunner, arms: list, do_rerank: bool) -> dict:
    runner.encode_queries()
    runner._ensure_model()
    pool_s = ChannelAPool(runner.sparse, tier="s")
    pool_d = ChannelAPool(runner.sparse, tier="d")
    newonly = NewOnly()

    r1_by_q, golds = {}, {}
    for q in tqdm(runner.queries, desc="round1", mininterval=1.0):
        r1_by_q[q.qid] = runner.round1_builder.build(q)
        golds[q.qid] = set(runner.gold_of(q.qid))

    per_seed: dict = {}
    # 基线优先：先跑 baseline 全种子，过了 35.4 硬闸才跑加权臂（任务"先停"）。
    ordered = (["baseline"] + [a for a in arms if a != "baseline"]
               if "baseline" in arms else list(arms))
    for arm in ordered:
        for S in SEEDS:
            scorer, ep = load_arm_scorer(runner, arm, S)
            scorer._arm = arm
            poolsA = {"S": {}, "D": {}}
            qtexts = {}
            top5, covT = {}, {"S": {}, "D": {}}
            for q in tqdm(runner.queries, desc=f"sel {arm} s{S}",
                          mininterval=1.0):
                r1 = r1_by_q[q.qid]
                terms = scorer.select(q, r1, k=5)
                poolsA["S"][q.qid] = pool_s.build(q, r1, terms)
                poolsA["D"][q.qid] = pool_d.build(q, r1, terms)
                qtexts[q.qid] = newonly.build(q, terms, r1.seeds)
                # top-5 类型（R = 运行时 Round1 页；exp72 口径）
                sig_gold, sig_ngr, sig_out = _sig_sets(
                    golds[q.qid], set(r1.pages), runner.page_keywords)
                agg = {"bridge": 0, "shared": 0, "self-fb": 0, "other": 0}
                for w in terms:
                    agg[type_of(w, sig_gold, sig_ngr, sig_out)] += 1
                top5[q.qid] = agg
                for tier in ("S", "D"):
                    covT[tier][q.qid] = int(
                        len(golds[q.qid] & set(poolsA[tier][q.qid]))
                        == len(golds[q.qid]))
            cell = {}
            for tier in ("S", "D"):
                if do_rerank:
                    ranked = runner.rerank(
                        f"exp90_{arm}_{tier}_s{S}", poolsA[tier],
                        qtexts, top_k=10)
                    h10, h5 = runner.hit_arrays(ranked)
                else:
                    h10 = h5 = None
                agg = {"bridge": 0, "shared": 0, "self-fb": 0, "other": 0}
                for c in top5.values():
                    for ty, n in c.items():
                        agg[ty] += n
                cell[tier] = {
                    "a10": float(h10.mean()) * 100 if h10 is not None else None,
                    "a5": float(h5.mean()) * 100 if h5 is not None else None,
                    "h10": h10,
                    "cov": float(np.mean([covT[tier][q.qid]
                                          for q in runner.queries])) * 100,
                    "pages": float(np.mean([len(poolsA[tier][q.qid])
                                            for q in runner.queries])),
                    "top5": agg}
            per_seed.setdefault(S, {})[arm] = cell
            del scorer
        # 硬闸①：baseline 全种子跑完即校，FAIL 先停（任务"否则先停"）
        if arm == "baseline" and do_rerank and \
                any(a != "baseline" for a in arms):
            base_d = [per_seed[S]["baseline"]["D"]["a10"] for S in SEEDS]
            m = float(np.mean(base_d))
            ok = abs(m - ANCHOR_D_QEXP) <= ANCHOR_TOL
            p(f"\n  硬闸① 基线 D+qexp All@10 = {m:.2f}（锚 {ANCHOR_D_QEXP}±"
              f"{ANCHOR_TOL}，逐种子 " + " ".join(f"{x:.1f}" for x in base_d) +
              f"）→ {'✓ PASS（管线复现，继续加权臂）' if ok else '✗ FAIL'}")
            if not ok:
                _write_report()
                raise SystemExit(
                    f"\nFATAL 硬闸① FAIL：基线 D+qexp {m:.2f} ∉ "
                    f"[{ANCHOR_D_QEXP-ANCHOR_TOL}, {ANCHOR_D_QEXP+ANCHOR_TOL}]"
                    " → 训练/评测管线漂移，W1/W2 Δ 不可信，先停。")
    return per_seed


# ----------------------------------------------------------------------
# 汇总 / 打印
# ----------------------------------------------------------------------
def print_main(per_seed: dict, arms: list, do_rerank: bool, nq: int) -> None:
    p("")
    p("=" * 92)
    p(f"  exp90 全量 dev（{nq} 条，两档 S/D，三臂）— "
      f"{'含 BGE rerank' if do_rerank else '无 rerank（覆盖/类型/diag 仍跑）'}")
    p("=" * 92)
    for tier in ("S", "D"):
        p(f"\n  ── 档 {tier}（S=σ45∪h5 / D=σ50∪h50；NewOnly qexp）──")
        p(f"    {'臂':<10} {'All@10 mean±sd | 42 43 44':>34} "
          f"{'All@5 mean±sd | 42 43 44':>34} {'覆盖%':>7} {'页数':>6} "
          f"| top-5(bridge/shared/self-fb/其它)")
        for arm in arms:
            per = [per_seed[S][arm][tier] for S in SEEDS]
            if do_rerank:
                a10 = [c["a10"] for c in per]
                a5 = [c["a5"] for c in per]
                a10s = f"{np.mean(a10):.1f}±{np.std(a10):.1f} | " + \
                       " ".join(f"{x:.1f}" for x in a10)
                a5s = f"{np.mean(a5):.1f}±{np.std(a5):.1f} | " + \
                      " ".join(f"{x:.1f}" for x in a5)
            else:
                a10s = a5s = "(无 rerank)"
            covm = float(np.mean([c["cov"] for c in per]))
            pgm = float(np.mean([c["pages"] for c in per]))
            tp = _agg_top5(per)
            p(f"    {arm:<10} {a10s:>34} {a5s:>34} {covm:>7.1f} {pgm:>6.0f} "
              f"| {tp['bridge']}/{tp['shared']}/{tp['self-fb']}/{tp['other']}")

    if not do_rerank:
        return
    if "baseline" in arms:
        base_d = [per_seed[S]["baseline"]["D"]["a10"] for S in SEEDS]
        m = float(np.mean(base_d))
        ok = abs(m - ANCHOR_D_QEXP) <= ANCHOR_TOL
        p(f"\n  硬闸① 基线 D+qexp All@10 = {m:.2f}（锚 {ANCHOR_D_QEXP}±"
          f"{ANCHOR_TOL}，逐种子 " + " ".join(f"{x:.1f}" for x in base_d) +
          f"）→ {'✓ PASS（管线复现，Δ 可解读）' if ok else '✗ FAIL（先查管线，Δ 不可信）'}")
    p("\n  Δ 相对基线（D 档 All@10，pp；逐种子 paired 95%CI）：")
    for arm in arms:
        if arm == "baseline":
            continue
        deltas = [per_seed[S][arm]["D"]["a10"] -
                  per_seed[S]["baseline"]["D"]["a10"] for S in SEEDS]
        cparts = []
        for S in SEEDS:
            ci = paired_diff_ci(per_seed[S][arm]["D"]["h10"],
                                per_seed[S]["baseline"]["D"]["h10"])
            cparts.append(f"s{S}[{ci['lo']:+.1f},{ci['hi']:+.1f}]")
        cis = "  ".join(cparts)
        d = float(np.mean(deltas))
        p(f"    {arm:<10}: {d:+.2f}（逐种子 " +
          " ".join(f"{x:+.1f}" for x in deltas) + f"）  {cis}")
        p(f"           → 判读：{_verdict(d)}")


def _verdict(d: float) -> str:
    if d > 0.5:
        return "超基线 >0.5（约 1 SD）→ 值得在另两集验证"
    if d < -0.5:
        return "低于基线 → 稀释 > 假负例修正，窄标签更对"
    return "噪声内 → 看诊断 rank 是否前移定机制是否生效"


def _agg_top5(per: list) -> dict:
    agg = {"bridge": 0, "shared": 0, "self-fb": 0, "other": 0}
    for c in per:
        for ty, n in c["top5"].items():
            agg[ty] += n
    return agg


def print_diag(diag: dict) -> None:
    p("")
    p("=" * 92)
    p("  诊断② —— A 档词 scorer rank（train 行，s42，逐字 exp88 口径）")
    p("  对照 exp88 基线：bridge p50≈2 / shared p50≈36 / self-fb p50≈102")
    p("=" * 92)
    for arm, d in diag.items():
        p(f"\n  [{arm}]（A 词命中 {d['n_scored']}）")
        p(f"    {'type':<13} {'n':>6} {'p50':>5} {'p90':>6}   "
          f"分桶(≤5/6-10/11-20/21-50/>50)")
        for ty in TYPES + ("evidence-only",):
            rb = np.array(d["A_rank"].get(ty, []))
            if len(rb) == 0:
                p(f"    {ty:<13} {'0':>6}")
                continue
            bk = {"≤5": 0, "6-10": 0, "11-20": 0, "21-50": 0, ">50": 0}
            for x in rb:
                bk["≤5" if x <= 5 else "6-10" if x <= 10 else
                   "11-20" if x <= 20 else "21-50" if x <= 50 else ">50"] += 1
            p(f"    {ty:<13} {len(rb):>6} {np.median(rb):>5.0f} "
              f"{np.percentile(rb, 90):>6.0f}   "
              + " ".join(f"{k}:{v}" for k, v in bk.items()))
    if "baseline" in diag:
        rb = np.array(diag["baseline"]["A_rank"].get("shared", []))
        if len(rb):
            med = float(np.median(rb))
            p(f"\n  硬闸② 基线 shared A 词 p50 = {med:.0f}（exp88 锚 ≈36）"
              f"→ {'✓ 复现' if abs(med - 36) <= 6 else '⚠ 偏离，先查诊断口径'}")
    p("\n  判读（预先说定）：")
    p("    shared p50 从 ~36 前移 + bridge 仍 2-4 → 机制生效、质量未稀释；")
    p("    shared 前移但 bridge 退化 → 质量被稀释，权重要调；")
    p("    shared 未前移 → 标签扩了但排序没动，瓶颈在别处（exp89 54.1% 上界）。")


def _write_report() -> None:
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    header = [
        "# exp90 —— A 档加权软标签：全量 dev 评测 + A 档词 rank 诊断（MuSiQue）",
        "",
        "臂 = baseline（warmstart_exp50，不重训）/ W1（type 净收益加权）/ "
        "W2（log1p(best_Δ) 加权）；档 = S(P_S=σ45∪h5) / D(P_D=σ50∪h50)；"
        "NewOnly qexp + BGE rerank。三臂唯一变量 = scorer（软标签）。",
        "",
        "硬闸：① baseline D+qexp All@10 = 35.4±0.5；② 诊断 baseline A 词 "
        "rank 复现 exp88（shared p50≈36 / bridge≈2-4）。",
        "",
    ]
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(header + L) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="baseline,w1,w2",
                    help="逗号分隔；w1/w2 需先完成训练")
    ap.add_argument("--no-rerank", action="store_true",
                    help="跳过 BGE（池覆盖/top-5类型/diag 仍跑，All@K 置空）")
    ap.add_argument("--diag-only", action="store_true",
                    help="只跑 A 档 rank 诊断（s42），不跑全量 dev 主指标")
    ap.add_argument("--diag-limit", type=int, default=None,
                    help="诊断 A 词采样上限（调试；默认全量 train 行）")
    args = ap.parse_args()
    do_rerank = not args.no_rerank
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    p("=" * 92)
    p("  exp90 step3 —— 全量 dev 评测 + A 档词 rank 诊断（MuSiQue）")
    p(f"  臂 = {arms}；档 = S/D；rerank = {do_rerank}；diag-only = "
      f"{args.diag_only}")
    p("=" * 92)

    runner = EvalRunner("musique")
    nq = len(runner.queries)

    # ---- 主评测优先：baseline 硬闸(35.4)不过就停，再跑加权臂（任务"先停"）----
    if not args.diag_only:
        per_seed = run_eval(runner, arms, do_rerank)
        print_main(per_seed, arms, do_rerank, nq)

    # ---- 诊断：A 档词（step1 sidecar = 训练实际标了的词）逐臂 scorer rank ----
    t0 = time.time()
    sideA = load_sidecar_a(SIDE_CAR, load_train_rows())
    p(f"\n  sidecar A 档词（train）：{len(sideA)} 条有 A 档词"
      f"（{(time.time()-t0)/60:.1f} min）")
    diag = {}
    for arm in arms:
        scorer, ep = load_arm_scorer(runner, arm, DIAG_SEED)
        scorer._arm = arm
        diag[arm] = diag_a_ranks(scorer, runner, sideA, args.diag_limit)
        p(f"  [diag] {arm} s{DIAG_SEED}/ep{ep} A 词 rank 完成")
        del scorer
    print_diag(diag)

    _write_report()
    p(f"\n  报告 → {REPORT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
