"""exp86 —— MuSiQue 训练侧 U 缺口断在哪一环（零重跑，只读诊断）。

背景（exp85）：
  exp85 证明 MuSiQue 训练侧 M 非空 query（seeds-only 稀疏 top-50 未覆盖的
  gold）里，|U∩V|=0 仅 43/13479 = 0.3%——候选词表**几乎总含**缺失 gold 的
  签名词，抬升失败**不是**"词表里没词"。本诊断回答"那失败断在哪一环"，
  三处含义不同（对论文 §7 表述影响不同）：

    ② 签名漏掉  名字(签名词)在 R 页**正文**里，但没进那 top-30 签名
                → 实现缺口，扩签名/换签名器可能有用
    ①-弱        名字不在 R 页签名里，但**正文**有词汇重叠
                → 有接触但都未进签名
    ①-强        名字与 R 页正文**完全无词汇接触**
                → 数据集属性（防检索捷径），方法前提在此不成立
    ③ 首轮太窄  该页的链上**前一跳页**本身不在 R 里
                → 链条在更早处断了（首轮深度问题，与 ①② 正交）

对象集（用户拍板 2026-08-31）：**全部 M 非空缺失 gold 页**（非仅 |U∩V|=0
的 43 条）。其中"签名已进词表 V"的页不是签名可达性缺口（词表已有它 →
排序问题，exp85 第 4 项显示其 scorer rank 偏后），单列为 ④ 上下文；
真正的断点归因（①②③）主报在"签名未进词表"的真缺口子集上，同时给全量
M 页口径便于对照。

定义（M/U/V 与 exp85 逐位同，可自校验）：
  V   = 行 vocab（round-1 签名并集 ∩ 训练词表）
  M   = gold − sparse(seeds, top-50)      （seeds-only 未覆盖的 gold）
  U   = ∪_{p∈M} sig(p)
  R   = 行 round1_pages 的页集合（round-1 窄池 dense@10∪sparse-lemma@10,
        K=10，已落盘；正是 V 的来源池 → 自洽）
  sig(p) = 该页 page_keywords top-30（已落盘签名）
  body(p) = 该页 corpus 正文经同一 TextPreprocessor 的 lemma 过滤（NOUN/
            PROPN/VERB/ADJ、len∈[2,30]、含字母、^[a-z0-9\\-\\.]+$）
  R_body = ∪_{r∈R} body(r)      （逐 query 一次）
  prev_hop(p) = 该页在 MuSiQue 推理链（train_queries.jsonl 的 hops）里
                的前一跳页 pid（hops[i-1]）

判据（真缺口页 sig∉V，按顺序归唯一类；全 M 页另计 ④/无签名）：
  ②      sig(p) ∩ R_body ≠ ∅
  ①-weak 否，且 body(p) ∩ R_body ≠ ∅
  ①-强    否，且 body(p) ∩ R_body = ∅
  ④      sig(p) ∩ V ≠ ∅（签名已进词表，非签名缺口 → 上下文）
  无签名  sig(p) = ∅
  ③（独立指标，非互斥）prev_hop(p) ∉ R（或该页链首/无 prev）

第 4 项（签名 top-30→top-50 反事实）：需签名生成中间产物（50/50 候选表，
KeyBERT 前）。经核查**未落盘**（page_keywords 仅存 KeyBERT 后 top-30），
按任务指示跳过 + 说明代价，不重跑签名生成。

只读：不重跑检索/重排/签名生成，不改现有文件。唯一计算 = 用到的页的正文
lemma 提取（spaCy，磁盘缓存一次，只算用到 R∪真缺口页 的页，非全库 84559）
+ 每 query 一次 sparse top-50。无 GPU、无 MiniLM、无 scorer。

用法（wqrag conda 环境；全量 ~10-20 min，瓶颈是正文 lemma，缓存后 ~3 min）：
    D:/conda_envs/wqrag/python.exe scripts/exp86_musique_gap_attribution.py
    D:/conda_envs/wqrag/python.exe scripts/exp86_musique_gap_attribution.py --limit 200
自检锚点（全量应逐位复现 exp85）：M 非空 = 13479 / M 空 = 4464 / |U∩V|=0 = 43。
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from termrelay.eval.runner import WQ  # noqa: E402
from termrelay.index.sparse import SparseRetriever  # noqa: E402
from termrelay.index.signatures import TextPreprocessor  # noqa: E402

# 路径（exp85 同口径，训练侧库）
LABEL = WQ / "data/processed/musique/pseudo_labels/musique_train_prf.jsonl"
SPLIT = WQ / "checkpoints/warmstart_exp50_musique/split.json"
SPARSE_DIR = str(ROOT / "indexes/musique_train/sparse")
PAGE_KW = WQ / "data/processed/musique/train_page_keywords.jsonl"
CORPUS = WQ / "data/processed/musique/train_corpus.jsonl"
TRAIN_Q = WQ / "data/processed/musique/train_queries.jsonl"
BODY_CACHE = WQ / "data/processed/musique/.cache/exp86_body_lemmas.pkl"

REPORT = ROOT / "reports" / "exp86_musique_gap_attribution.md"
L: list = []


def p(*a) -> None:
    line = " ".join(str(x) for x in a)
    print(line, flush=True)
    L.append(line)


def pct(num, den) -> float:
    return 100.0 * num / max(den, 1)


def load_train_rows():
    """标签行 ∩ train split（行序 = 文件序）。"""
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


def load_page_keywords():
    sig = {}
    with open(PAGE_KW, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                e = json.loads(line)
                sig[e["passage_id"]] = [k for k, _ in zip(
                    e["keywords"], e["scores"])]
    return sig  # pid -> list[str] (top-30, 分数降序)


def load_corpus_text():
    text = {}
    with open(CORPUS, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                e = json.loads(line)
                text[e["pid"]] = e.get("text") or e.get("text_head") or ""
    return text


def load_hop_chains():
    """prev_hop: pid -> 前一跳 pid（链上 i-1 → i）。"""
    prev_hop: dict = {}
    with open(TRAIN_Q, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            e = json.loads(line)
            hops = e.get("hops") or []
            for i in range(1, len(hops)):
                cur, prev = hops[i].get("pid"), hops[i - 1].get("pid")
                if cur and prev:
                    prev_hop[cur] = prev
    return prev_hop


def load_body_cache() -> dict:
    if BODY_CACHE.exists():
        with open(BODY_CACHE, "rb") as f:
            return pickle.load(f)
    return {}


def lemmatize_pids(need_pids, corpus_text, cache, save: bool) -> dict:
    """对 need_pids 取正文 lemma 集合（同 TextPreprocessor 过滤）。
    命中缓存的 pid 直接取；缺的批量提取。save=True 时回写缓存。"""
    missing = [pid for pid in need_pids
               if pid in corpus_text and pid not in cache]
    if missing:
        p(f"  正文 lemma 提取 {len(missing)} 页（spaCy，"
          f"缓存命中 {len(need_pids)-len(missing)}）...")
        t0 = time.time()
        pre = TextPreprocessor()
        lemmas = pre.extract_lemmas_batch([corpus_text[pid]
                                           for pid in missing])
        for pid, ls in zip(missing, lemmas):
            cache[pid] = frozenset(ls)
        p(f"  正文 lemma 完成 {len(missing)} 页，用时 "
          f"{(time.time()-t0)/60:.1f} min")
    if save:
        BODY_CACHE.parent.mkdir(parents=True, exist_ok=True)
        with open(BODY_CACHE, "wb") as f:
            pickle.dump(cache, f)
        p(f"  正文 lemma 缓存 → {BODY_CACHE}")
    return cache


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None,
                    help="smoke：只处理前 N 条 train 行（自检锚点会失效）")
    args = ap.parse_args()
    full = args.limit is None

    p("=" * 92)
    p("  exp86 —— MuSiQue 训练侧 U 缺口断在哪一环（零重跑，只读诊断）")
    p("  对象 = 全部 M 非空缺失 gold 页（M = gold − sparse(seeds, top-50)）")
    p("  R = round1_pages（round-1 窄池，V 的来源池，K=10）")
    if not full:
        p(f"  [SMOKE --limit {args.limit}] 仅前 N 行，自检锚点不适用")
    p("=" * 92)

    rows = load_train_rows()
    if not full:
        rows = rows[:args.limit]
    p(f"  训练标签行 {len(rows)}（split=train）")

    sig = load_page_keywords()        # pid -> list (top-30)
    corpus_text = load_corpus_text()
    prev_hop = load_hop_chains()
    p(f"  签名页 {len(sig)} / 正文页 {len(corpus_text)} / "
      f"链 prev_hop 条目 {len(prev_hop)}")

    sparse = SparseRetriever.load(SPARSE_DIR)
    body_cache = load_body_cache()

    # ── 累积器 ──
    n_m_empty = 0
    n_m_nonempty = 0
    u_v_zero = 0
    c_all = dict(cat2=0, cat1w=0, cat1s=0, cat4=0, nosig=0)
    c_gap = dict(cat2=0, cat1w=0, cat1s=0, nosig=0)   # 真缺口（sig∉V）
    c2h = {2: 0, 3: 0, 4: 0}
    c1wh = {2: 0, 3: 0, 4: 0}
    c1sh = {2: 0, 3: 0, 4: 0}
    c4h = {2: 0, 3: 0, 4: 0}
    nosh = {2: 0, 3: 0, 4: 0}
    gap_h = {2: 0, 3: 0, 4: 0}
    allh = {2: 0, 3: 0, 4: 0}
    # ③（prev-hop ∉ R），独立指标
    prev_notin_r_all = 0
    prev_notin_r_gap = 0
    prev_in_r_all = 0
    prev_in_r_gap = 0
    prev_none_all = 0            # 该页在链上找不到 prev（链首/未入链）
    prev_h = {2: 0, 3: 0, 4: 0}
    prev_notin_r_1s = 0          # ①-强 且 prev∉R
    u_in_v_frac = []             # 每 query: |U∩V|/|U|

    need_pids: set = set()
    rows2 = []                    # (R_set, h, [(pg, has_prev, prev_in_R), ...])
    t0 = time.time()

    # ── Pass 1（无正文）：M / R / 自检 / ④ / 无签名 / ③ ──
    for r in rows:
        V = set(r["vocab"])
        seeds = set(r["seed_keywords"])
        gold = set(r["target_passage_ids"])
        h = r.get("n_hops")
        if h not in (2, 3, 4):
            h = 2
        # M = gold − sparse(seeds, top-50)   （exp85 逐字同）
        pool_s = {x.passage_id for x in
                  sparse.retrieve(sorted(seeds), top_k=50)}
        M = gold - pool_s
        if not M:
            n_m_empty += 1
            continue
        n_m_nonempty += 1
        R = [pg["pid"] for pg in r.get("round1_pages", [])]
        R_set = set(R)
        for pg in R_set:
            need_pids.add(pg)

        # 自检：U 与 |U∩V|
        U = set()
        for pg in M:
            U.update(sig.get(pg, ()))
        uiv = U & V
        if not uiv:
            u_v_zero += 1
        u_in_v_frac.append(len(uiv) / len(U) if U else 0.0)

        allh[h] += len(M)      # 该 hop 的全 M 页数（分层分母，非 query 数）
        gap_list = []
        for pg in M:
            prev = prev_hop.get(pg)
            has_prev = prev is not None
            prev_in_R = has_prev and (prev in R_set)
            # ③ 指标（全 M 页，独立）
            if not has_prev:
                prev_none_all += 1
            elif prev_in_R:
                prev_in_r_all += 1
            else:
                prev_notin_r_all += 1
                prev_h[h] += 1
            sg = sig.get(pg, [])
            if not sg:
                # 无签名（也是 sig∉V → 归真缺口子集）
                c_all["nosig"] += 1
                c_gap["nosig"] += 1
                nosh[h] += 1
                gap_h[h] += 1
                if has_prev and not prev_in_R:
                    prev_notin_r_gap += 1
                if has_prev and prev_in_R:
                    prev_in_r_gap += 1
                continue
            sset = set(sg)
            if sset & V:
                # ④ 签名已进词表（非签名缺口 → 上下文）
                c_all["cat4"] += 1
                c4h[h] += 1
                continue
            # 真缺口（有签名且 sig∉V）：③ 指标 + 交给 Pass 2 判 ②/①
            gap_h[h] += 1
            if has_prev and not prev_in_R:
                prev_notin_r_gap += 1
            if has_prev and prev_in_R:
                prev_in_r_gap += 1
            need_pids.add(pg)
            gap_list.append((pg, has_prev, prev_in_R))
        if gap_list:
            rows2.append((R_set, h, gap_list))

    # 正文 lemma（只算 R∪真缺口页；全量时落缓存）
    lemmatize_pids(sorted(need_pids), corpus_text, body_cache, save=full)

    # ── Pass 2（需正文）：真缺口页 ② / ①-弱 / ①-强 ──
    for R_set, h, gap_list in rows2:
        R_body = set()
        for pid in R_set:
            b = body_cache.get(pid)
            if b:
                R_body |= b
        for pg, has_prev, prev_in_R in gap_list:
            sset = set(sig[pg])
            bpg = body_cache.get(pg, frozenset())
            if sset & R_body:
                c_all["cat2"] += 1
                c_gap["cat2"] += 1
                c2h[h] += 1
            elif bpg & R_body:
                c_all["cat1w"] += 1
                c_gap["cat1w"] += 1
                c1wh[h] += 1
            else:
                c_all["cat1s"] += 1
                c_gap["cat1s"] += 1
                c1sh[h] += 1
                if has_prev and not prev_in_R:
                    prev_notin_r_1s += 1

    # ── 汇总 ──
    n_all = sum(c_all.values())
    n_gap = sum(c_gap.values())
    n_all_withsig = n_all - c_all["nosig"]
    p("")
    p("=" * 92)
    p(f"  [musique] train n={len(rows)}（split=train），用时 "
      f"{(time.time()-t0)/60:.1f} min")
    p("=" * 92)
    p(f"  ── 0. 自检（全量应复现 exp85）──")
    p(f"    M 空（seeds-only 全覆盖）: {n_m_empty}（exp85 锚 4464）")
    p(f"    M 非空: {n_m_nonempty}（exp85 锚 13479）")
    p(f"    |U∩V|=0: {u_v_zero}（exp85 锚 43）")
    p(f"    |U∩V|/|U| 均值（query 级，M 非空）: "
      f"{sum(u_in_v_frac)/max(len(u_in_v_frac),1):.3f}")
    p(f"    签名已进词表页比例（page 级，cat4/有签名 M 页）: "
      f"{pct(c_all['cat4'], n_all_withsig):.1f}%")
    p("")
    p(f"  ── 1. 断点归类（互斥；全 M 页 n={n_all}；真缺口 sig∉V n={n_gap}）──")
    p(f"    口径             全 M 页            真缺口子集")
    p(f"    ② 签名漏掉       {c_all['cat2']:>5} "
      f"({pct(c_all['cat2'], n_all):5.1f}%)     {c_gap['cat2']:>5} "
      f"({pct(c_gap['cat2'], n_gap):5.1f}%)")
    p(f"    ①-弱 正文重叠    {c_all['cat1w']:>5} "
      f"({pct(c_all['cat1w'], n_all):5.1f}%)     {c_gap['cat1w']:>5} "
      f"({pct(c_gap['cat1w'], n_gap):5.1f}%)")
    p(f"    ①-强 无接触      {c_all['cat1s']:>5} "
      f"({pct(c_all['cat1s'], n_all):5.1f}%)     {c_gap['cat1s']:>5} "
      f"({pct(c_gap['cat1s'], n_gap):5.1f}%)")
    p(f"    ④ 签名已进词表   {c_all['cat4']:>5} "
      f"({pct(c_all['cat4'], n_all):5.1f}%)     —（子集定义排除）")
    p(f"    无签名页         {c_all['nosig']:>5} "
      f"({pct(c_all['nosig'], n_all):5.1f}%)     {c_gap['nosig']:>5} "
      f"({pct(c_gap['nosig'], n_gap):5.1f}%)")
    p("")
    p(f"  ── 2. ③ 首轮太窄（链上前一跳页 ∉ R；独立指标，与 ①② 正交）──")
    p(f"    全 M 页:  prev∉R {prev_notin_r_all}/{n_all} = "
      f"{pct(prev_notin_r_all, n_all):.1f}%"
      f"（prev∈R {prev_in_r_all}，无 prev/链首 {prev_none_all}）")
    p(f"    真缺口页: prev∉R {prev_notin_r_gap}/{n_gap} = "
      f"{pct(prev_notin_r_gap, n_gap):.1f}%"
      f"（prev∈R {prev_in_r_gap}）")
    p(f"    其中 ①-强 且 prev∉R: {prev_notin_r_1s}/{c_all['cat1s']} = "
      f"{pct(prev_notin_r_1s, c_all['cat1s']):.1f}%"
      f"（①-强 的无接触有多少是链条更早断裂所致）")
    p("")
    p(f"  ── 3. 按 hop 分层（分母 = 该 hop 全 M 页）──")
    p(f"    真缺口子集 hop 分布: 2跳 {gap_h[2]} / 3跳 {gap_h[3]} / "
      f"4跳 {gap_h[4]}")
    p(f"    hop   全M页    ②漏    ①弱    ①强    ④进表   ③prev∉R")
    for h in (2, 3, 4):
        na = allh[h]
        p(f"    {h}跳   {na:>5}   "
          f"{pct(c2h[h], na):4.1f}%  {pct(c1wh[h], na):4.1f}%  "
          f"{pct(c1sh[h], na):4.1f}%  {pct(c4h[h], na):4.1f}%  "
          f"{pct(prev_h[h], na):4.1f}%")
    p("")
    p(f"  ── 4. 签名 top-30→top-50 反事实 ──")
    p(f"    跳过：签名生成中间产物（50/50 候选表，KeyBERT 前）未落盘；")
    p(f"    page_keywords 仅存 KeyBERT 后 top-30（max 30）。重跑签名生成")
    p(f"    违反零重跑约束，按任务指示不执行。若需：对用到的页重跑")
    p(f"    TFIDF50+YAKE50→KeyBERT top-50（无 GPU，CPU，约 30-60 min）。")
    p("")
    p(f"  ── 判读（预先说定，只报数不下结论）──")
    p(f"    ② 主导 → 签名容量是瓶颈，扩大签名值得评估；")
    p(f"    ①-强 主导 → 缺失页与 R 无任何词汇接触，数据集属性，方法前提不成立；")
    p(f"    ③ 主导 → 首轮太窄，链条在更早处断裂。")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    p(f"\n  报告 → {REPORT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
