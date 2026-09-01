"""exp89 —— shared A 词的净覆盖收益（零重训，纯稀疏 top-50）。

背景（exp88）：
  shared 词有单页抬升力（占 A 档 60.7%）且系统性未标注（仅 18.4% 被贪心
  标签覆盖）。但**单页 flip ≠ 净覆盖增益**：shared 词同时抬非 gold 页，可能
  把已覆盖的 gold 页挤出 top-50。扩大标签前必须先定这件事。

做法（纯稀疏 top-50 覆盖，无 rerank/训练/不动 scorer）：
  对每条 M 非空 query（M = gold − sparse(seeds, top-50)），构造词集各检索一次：
      基线    S（seeds）
      +bridgeA  S ∪ {该 query 的 bridge A 词}
      +sharedA  S ∪ {该 query 的 shared A 词}
      +allA     S ∪ {全部 A 词}
  A 词 = exp88 口径 + seed guard：加该词后某缺失 gold 页 rank_after≤50，
  且**该词非 seed**（seed 加它是 no-op，双倍计是 exp88 的 ~3.3% A 污染，此处
  排除）。类型 = exp72/exp84（bridge/shared/self-fb，相对 R=round1_pages）。
  rank 线性 = base + col_w，与"把词加进 seeds 重检索"逐位一致（前 40 query
  用 retrieve 交叉校验）。

⚠ 结构性事实（影响判读，先说清）：
  A 词按"能抬某缺失页进 top-50"定义，只在 M 非空 query 上存在；M 非空 ⟺
  基线 S 未全覆盖 gold → **基线 full 恒 0%，二值 pushout(全→不全) 恒 0**。
  shared 词"抬 1 缺失页、挤 1 已覆盖页"不改变二值 full，但体现在 **gold
  进池集合**的 gained/lost 上：挤出 → lost 涨。故**逐 query 的
  gained/lost/net 才是"抬升 vs 挤出"的净信号**，二值 full 仅作对照。
  逐 query：
      gained = (arm_gold∩pool) − (base_gold∩pool)   新增进池的 gold 页
      lost   = (base_gold∩pool) − (arm_gold∩pool)   被挤出的 gold 页
      net    = gained − lost
  报 gained/lost/net 三数分开（不只看 net，才能分"抬升弱"vs"抬升强但挤出强"）。

报（三集，训练侧，MuSiQue 优先）：
  0. 库内自检：gold 页在训练库的比例（exp85 首跑 eval 库 8.6% 的坑）
  1. 完整覆盖率（全 gold 进 top-50）四臂（基线在 M 非空子集恒 0）
  2. gained / lost / net（逐 query 求和 + 每 query 均值），四臂
  3. 词数对照：各臂平均加几词（+sharedA≈2.94、+allA≈4.85，exp88 值）
  4. 每词净收益 = net / 加词数（+ gained/词、lost/词），按臂
  +allA 完整覆盖率 = "完美选中全部 A 词"的上界（与现有系统覆盖率的差 =
  本路线天花板）。

判读（预先说定，修正版）：
  lost≈0, gained>0        → shared 净增益，假负例成立，扩标签值得做；
  gained≈lost（都不小）    → 零和交换，现有窄标签是对的，不改；
  gained<lost             → shared 有害，softmax 压低它们是正确行为；
  gained 与 lost 都很小    → shared 单页抬升力在多词共存时消失（exp88 单词
                              测不到，exp89 一次加 2.94 词才暴露）。

自检锚点（musique，应复现 exp85/88）：M 空 4464 / M 非空 13479 /
|U∩V| 均值 13.66 / rank 校验 0。

用法（wqrag conda 环境，纯 CPU，~2-3 min/集）：
    D:/conda_envs/wqrag/python.exe scripts/exp89_sharedA_net_coverage.py
    D:/conda_envs/wqrag/python.exe scripts/exp89_sharedA_net_coverage.py --datasets musique
    D:/conda_envs/wqrag/python.exe scripts/exp89_sharedA_net_coverage.py --limit 200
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

WQ = ROOT                                  # 本地布局（原 wqrag 旧目录已退役）
LABEL_FILES = {
    "musique": WQ / "data/processed/musique/pseudo_labels/"
               "musique_train_prf.jsonl",
    "2wiki": WQ / "data/processed/2wiki/pseudo_labels/"
             "2wiki_train_prf.jsonl",
    "hotpotqa": WQ / "data/processed/pseudo_labels/"
                "dev_distractor_prf_v3.jsonl",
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
TYPES = ("bridge", "shared", "self-fb")
ARMS = ("bridge", "shared", "all")
REPORT = ROOT / "reports" / "exp89_sharedA_net_coverage.md"
L: list = []


def p(*a) -> None:
    line = " ".join(str(x) for x in a)
    print(line, flush=True)
    L.append(line)


def pct(num, den) -> float:
    return 100.0 * num / max(den, 1)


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


def run_dataset(ds: str, limit: int | None) -> dict:
    spec_lib = TRAIN_LIB[ds]
    if spec_lib is None:
        p(f"  [{ds}] 跳过：TRAIN_LIB[ds] 未配置（无训练稀疏索引/page_keywords）")
        return None
    pk_path = spec_lib["page_keywords"]
    sparse = SparseRetriever.load(spec_lib["sparse"])
    Mmat = sparse.matrix
    kw_to_id = sparse.keyword_to_id
    Vlen = Mmat.shape[1]
    lib_pids = set(sparse.passage_ids)
    pid2idx = {pid: i for i, pid in enumerate(sparse.passage_ids)}

    page_kw_sets = {pid: {k for k, _ in v}
                    for pid, v in load_pk(pk_path).items()}

    rows = load_rows(ds)
    if limit is not None:
        rows = rows[:limit]
    p(f"  [{ds}] train 行 {len(rows)}（库 {len(lib_pids)} 页）")

    # 词的列贡献（CSC：indptr 按列(词)索引）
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
    uiv_sizes = []
    rankcheck_bad = 0
    # 库内自检
    gold_occ = 0
    gold_not_in_lib = 0
    # 覆盖统计（M 非空子集）
    full = {"base": 0, "bridge": 0, "shared": 0, "all": 0}
    gained = {"bridge": 0, "shared": 0, "all": 0}
    lost = {"bridge": 0, "shared": 0, "all": 0}
    flip = {"bridge": 0, "shared": 0, "all": 0}
    pushout = {"bridge": 0, "shared": 0, "all": 0}
    words = {"bridge": 0, "shared": 0, "all": 0}
    a_by_type = {t: 0 for t in TYPES}
    n_m = 0

    for r in tqdm(rows, desc=f"{ds}-cov", mininterval=1.0):
        Vset = set(r["vocab"])
        seeds = set(r["seed_keywords"])
        all_gold = set(r["target_passage_ids"])
        for g in all_gold:
            gold_occ += 1
            if g not in lib_pids:
                gold_not_in_lib += 1

        # base 分数 + pool（seeds-only，与 exp85/88 同口径）
        qv = np.zeros(Vlen, dtype=np.float32)
        for kw in seeds:
            if kw in kw_to_id:
                qv[kw_to_id[kw]] = 1.0
        base = Mmat @ qv
        pool_base = {res.passage_id for res in
                     sparse.retrieve(sorted(seeds), top_k=50)}
        M = all_gold - pool_base
        if not M:
            n_m_empty += 1
            continue
        n_m += 1
        Mlist = [pg for pg in M if pg in pid2idx]
        base_rank = {pg: int(np.sum(base > base[pid2idx[pg]])) + 1
                     for pg in Mlist}
        if n_m <= 40:
            rmap = {res.passage_id: i + 1 for i, res in
                    enumerate(sparse.retrieve(sorted(seeds), top_k=50))}
            for pg, rk in base_rank.items():
                if rk <= 50 and rmap.get(pg) != rk:
                    rankcheck_bad += 1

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

        U = set()
        for pg in M:
            U |= page_kw_sets.get(pg, set())
        U_V = [w for w in U if w in Vset]
        uiv_sizes.append(len(U_V))

        # 识别 A 词（按类型，seed guard：seed 加它是 no-op → 不计 A）
        A_bridge, A_shared, A_self = [], [], []
        if U_V and Mlist:
            midx = [pid2idx[pg] for pg in Mlist]
            for w in U_V:
                if w in seeds:            # seed → no-op，排除（exp88 ~3.3% 污染）
                    continue
                col = wordcols.get(w)
                if col is None:
                    continue
                cols, vals = col
                s = base.copy()
                s[cols] += vals
                ra = np.fromiter((int(np.sum(s > s[j])) + 1
                                  for j in midx),
                                 dtype=np.float64, count=len(midx))
                if ra.min() > 50:
                    continue
                ty = classify(w, sig_gold, sig_ngr, sig_out)
                a_by_type[ty] += 1
                if ty == "bridge":
                    A_bridge.append(w)
                elif ty == "shared":
                    A_shared.append(w)
                else:
                    A_self.append(w)
        A_all = A_bridge + A_shared + A_self

        base_gold_in = set(all_gold) & pool_base
        base_full = (len(base_gold_in) == len(all_gold))   # 恒 False（M 非空）
        full["base"] += int(base_full)
        for arm, alist in (("bridge", A_bridge), ("shared", A_shared),
                           ("all", A_all)):
            added = [w for w in alist if w not in seeds]
            if not added:
                continue                       # 与基线同，gained/lost=0
            pool_arm = {res.passage_id for res in
                        sparse.retrieve(sorted(seeds) + sorted(set(added)),
                                        top_k=50)}
            arm_gold_in = set(all_gold) & pool_arm
            arm_full = (len(arm_gold_in) == len(all_gold))
            full[arm] += int(arm_full)
            gained[arm] += len(arm_gold_in - base_gold_in)
            lost[arm] += len(base_gold_in - arm_gold_in)
            words[arm] += len(set(added))
            if base_full and not arm_full:
                pushout[arm] += 1
            elif (not base_full) and arm_full:
                flip[arm] += 1

    return {"ds": ds, "n": len(rows), "n_m": n_m, "n_m_empty": n_m_empty,
            "uiv_mean": float(np.mean(uiv_sizes)) if uiv_sizes else 0.0,
            "rankcheck_bad": rankcheck_bad,
            "gold_occ": gold_occ, "gold_not_in_lib": gold_not_in_lib,
            "full": full, "gained": gained, "lost": lost, "flip": flip,
            "pushout": pushout, "words": words, "a_by_type": a_by_type}


def print_res(res: dict) -> None:
    ds, n_m = res["ds"], res["n_m"]
    p("")
    p("=" * 92)
    p(f"  [{ds}] train n={res['n']}（M 非空 {n_m}；覆盖统计在此子集）")
    p("=" * 92)
    p(f"  ── 0. 自检 ──")
    gmiss = pct(res["gold_not_in_lib"], res["gold_occ"])
    p(f"    M 空: {res['n_m_empty']}（musique 锚 4464）")
    p(f"    M 非空: {n_m}（musique 锚 13479）")
    p(f"    |U∩V| 均值: {res['uiv_mean']:.2f}（musique 锚 13.66）")
    p(f"    rank 校验不符: {res['rankcheck_bad']}（应 0）")
    p(f"    gold 页在训练库: "
      f"{res['gold_occ']-res['gold_not_in_lib']}/{res['gold_occ']} = "
      f"{100-gmiss:.2f}%（缺失 {gmiss:.2f}%；>0 → 绝对覆盖受上限压，"
      f"臂间比较仍有效）")
    a_tot = sum(res["a_by_type"].values())
    p(f"    A 词总数(seed guard 后): {a_tot}（bridge "
      f"{res['a_by_type']['bridge']} / shared {res['a_by_type']['shared']} / "
      f"self-fb {res['a_by_type']['self-fb']}）")
    p(f"  ── 1. 完整覆盖率（全 gold 进 top-50；M 非空子集，基线恒 0）──")
    for arm in ("base", "bridge", "shared", "all"):
        lab = {"base": "基线 S", "bridge": "+bridgeA", "shared": "+sharedA",
               "all": "+allA"}[arm]
        p(f"    {lab:<10}: {res['full'][arm]}/{n_m} = "
          f"{pct(res['full'][arm], n_m):5.1f}%")
    p(f"    （+allA = 完美选中全部 A 词的上界；与现有系统覆盖率的差 = "
      f"本路线天花板）")
    p(f"  ── 2. gained / lost / net（逐 query gold 进池集合差；求和+每query）──")
    p(f"    臂         gained   lost    net=f−l   |每query: gained lost net")
    for arm in ARMS:
        lab = {"bridge": "+bridgeA", "shared": "+sharedA", "all": "+allA"}[arm]
        net = res["gained"][arm] - res["lost"][arm]
        p(f"    {lab:<10}   {res['gained'][arm]:>6}  {res['lost'][arm]:>5}"
          f"  {net:>+7}   |  {res['gained'][arm]/max(n_m,1):5.3f} "
          f"{res['lost'][arm]/max(n_m,1):5.3f} {net/max(n_m,1):+6.3f}")
    p(f"    （二值对照：flip {res['flip']} / 挤出 {res['pushout']}；"
      f"基线 full=0、pushout 恒 0 由构造）")
    p(f"  ── 3. 词数对照 ──")
    for arm in ARMS:
        lab = {"bridge": "+bridgeA", "shared": "+sharedA", "all": "+allA"}[arm]
        p(f"    {lab:<10}: 平均加词 {res['words'][arm]/max(n_m,1):.2f}"
          f"（对照 exp88：sharedA≈2.94 / allA≈4.85）")
    p(f"  ── 4. 每词净收益 = net / 加词总数 ──")
    for arm in ARMS:
        lab = {"bridge": "+bridgeA", "shared": "+sharedA", "all": "+allA"}[arm]
        w = res["words"][arm]
        net = res["gained"][arm] - res["lost"][arm]
        p(f"    {lab:<10}: net/词 = {net/max(w,1):+.4f}   "
          f"gained/词 = {res['gained'][arm]/max(w,1):.4f}   "
          f"lost/词 = {res['lost'][arm]/max(w,1):.4f}")
    p(f"    （bridge 每词 net 应远高于 shared → 量化该差距）")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="musique,2wiki,hotpotqa")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    p("=" * 92)
    p("  exp89 —— shared A 词的净覆盖收益（零重训，纯稀疏 top-50）")
    p("  臂 = S / S∪bridgeA / S∪sharedA / S∪allA；净信号 = gained/lost/net")
    p("  ⚠ M 非空子集：基线 full 恒 0、二值 pushout 恒 0；seed 不计 A")
    p("=" * 92)
    for ds in args.datasets.split(","):
        res = run_dataset(ds, args.limit)
        if res is not None:
            print_res(res)
    p("")
    p("── 判读（预先说定，修正版）──")
    p("  lost≈0, gained>0   → shared 净增益，假负例成立，扩标签值得做；")
    p("  gained≈lost(都不小) → 零和交换，现有窄标签是对的，不改；")
    p("  gained<lost        → shared 有害，softmax 压低它们是正确行为；")
    p("  gained、lost 都很小 → shared 单页抬升力在多词共存时消失（exp89 才暴露）。")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    p(f"\n  报告 → {REPORT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
