"""RM3 / CEQE 迁移验收：100 条 sanity 与旧产物逐位比对（exp81 前置）。

在新框架上跑 RM3Selector / CEQESelector / BridgeTermScorer 三个选词器，
用与 exp79/exp80 **同一批** 100 条 query（HotpotQA val 741 按 qid 排序
前 100），与旧产物逐位比对。选词是纯 CPU 确定性的（RM3 完全是；
CEQE 的 BERT 前向在同一设备同一批也应确定），所以 **top-5 必须逐位
相同，不接受容差**。若不同，先查三条硬约束：
  1. R = dense-10 ∪ sparse-lemma-10 并集（不是 RRF top-K）
  2. tf 统计 = 批量版过滤（含 _VALID_TOKEN_RE）
  3. ω(p) = Σ1/(1+rank)，无 RRF k=60 常数

比对锚：
  RM3    vs reports/exp79_step1_sample100.jsonl (selector=rm3)
  CEQE   vs reports/exp80_step1_sample100.jsonl (selector=ceqe)
  scorer vs reports/exp79_step1_sample100.jsonl (selector=qhead)

检查期望值 = 旧报告数值：
  RM3 : 1. lemma 0 / 表层 2；2. 数字 1、停用词 0、碎片 0；
        3. V\\S 100/100；3b. 0/500；5. 确定性 100/100
  CEQE: 1. lemma 0 / 表层 37；2. 数字 1、停用词 2、碎片 0；
        3. V\\S 100/100；3b. 0/500；5. 确定性 100/100；
        6. 三方重合 CEQE×RM3=2.65 / CEQE×scorer=0.88 / RM3×scorer=0.84

λ 不变性不在本次验收内（exp79 已证 V\\S 上 q(w)=0、λ 只是正缩放；
新 selector 的 select() 不含 λ）。检查 4（P_S gold 覆盖）需要下游池，
不在选词器验收范围。

额外决策：
  (i) CEQE 页嵌入缓存复用旧仓库产物（config 键逐字对齐，含
      "models/bert-base-uncased" 原始写法）——保证与旧 top-5 逐位
      一致（重编码有 fp16 末位风险），且零重复编码。
  (ii) scorer = warmstart_prf_p77 s42 dev_all argmax（与 exp79 同族）。

用法（项目根目录，wqrag env）：
    python scripts/verify_rm3_ceqe_sanity.py        # 需 GPU
退出码：0 = 全部逐位一致；1 = 有失败项。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from spacy.lang.en.stop_words import STOP_WORDS  # noqa: E402
from tqdm import tqdm  # noqa: E402

from termrelay.eval.runner import QUOTA, WQ, EvalRunner  # noqa: E402
from termrelay.index.signatures import _VALID_TOKEN_RE  # noqa: E402
from termrelay.retrieve.candidates import HybridCandidateGenerator  # noqa: E402
from termrelay.select.ceqe import CEQESelector  # noqa: E402
from termrelay.select.rm3 import RM3Selector  # noqa: E402

N = 100
OLD79 = WQ / "reports" / "exp79_step1_sample100.jsonl"
OLD80 = WQ / "reports" / "exp80_step1_sample100.jsonl"
CEQE_CACHE = WQ / "data" / "processed" / "pseudo_labels" / ".cache" \
    / "exp80_ceqe_page_terms.pkl"
CEQE_MODEL = str(WQ / "models" / "bert-base-uncased")
CEQE_MODEL_TAG = "models/bert-base-uncased"   # 旧缓存 config 键（逐字）

FAIL: list = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  {'✓' if ok else '✗'} {name}"
          + (f" — {detail}" if detail else ""), flush=True)
    if not ok:
        FAIL.append(name)


def page_title(pid: str) -> str:
    return pid.split(" | ")[0]


def dedup(pids):
    out, seen = [], set()
    for x in pids:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def load_rows(path, selectors):
    rows: dict = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec["selector"] in selectors:
                rows.setdefault(rec["query_id"], {})[rec["selector"]] = rec
    return rows


def main() -> int:
    rows79 = load_rows(OLD79, {"rm3", "qhead"})
    rows80 = load_rows(OLD80, {"ceqe"})

    runner = EvalRunner("hotpotqa")
    qids = sorted(q.qid for q in runner.queries)[:N]
    qmap = {q.qid: q for q in runner.queries}
    print(f"批次 = HotpotQA val {len(runner.queries)} 按 qid 排序前 {N}；"
          f"与旧产物同批 = "
          f"{qids == sorted(rows79) == sorted(rows80)}", flush=True)
    check("批次与旧产物一致", qids == sorted(rows79) == sorted(rows80))

    # ---- 三个 selector ----
    runner._ensure_model()
    cand_gen = HybridCandidateGenerator(
        dense_page_index=runner.dense, sparse_retriever=runner.sparse,
        page_keywords=runner.page_keywords, sbert_model=runner._model,
        preprocessor=runner.preprocessor, top_k_dense=50, top_k_sparse=50)
    rm3 = RM3Selector(cand_gen, runner.preprocessor, runner.text_of)
    ceqe = CEQESelector(cand_gen, runner.text_of, model_path=CEQE_MODEL,
                        device=runner.device, cache_path=CEQE_CACHE,
                        cache_model_tag=CEQE_MODEL_TAG)
    print(f"CEQE 页嵌入缓存: {CEQE_CACHE.name}"
          f"（config 命中 = {len(ceqe._cache)} 页）", flush=True)
    scorer, ep = runner.load_scorer(42)
    print(f"scorer = warmstart_prf_p77 s42/ep{ep}", flush=True)
    runner.encode_queries()   # 管线约定：选词前批量编码查询（scorer 用）

    # ---- Round1（深度 50，[:10] 切片 = R；与旧 fixture 同源） ----
    r1_of = {}
    for qid in tqdm(qids, desc="round1", mininterval=1.0):
        r1_of[qid] = runner.round1_builder.build(qmap[qid])

    # R 页全局去重预热（旧脚本口径：一次批量）
    r_pids: set = set()
    for qid in qids:
        r1 = r1_of[qid]
        r_pids.update(pid for pid, _ in
                      list(r1.dense_scores[:10]) + list(r1.sparse_scores[:10]))
    rm3.warm_pids(sorted(r_pids))
    ceqe.warm_pids(sorted(r_pids))

    # ---- 逐 query 选词（双 pass 验确定性） ----
    sel_rm3, sel_rm3_2 = {}, {}
    sel_ceqe, sel_ceqe_2 = {}, {}
    sel_scorer = {}
    for qid in tqdm(qids, desc="select", mininterval=1.0):
        q, r1 = qmap[qid], r1_of[qid]
        sel_rm3[qid] = rm3.select(q, r1, QUOTA)
        sel_rm3_2[qid] = rm3.select(q, r1, QUOTA)
        sel_ceqe[qid] = ceqe.select(q, r1, QUOTA)
        sel_ceqe_2[qid] = ceqe.select(q, r1, QUOTA)
        sel_scorer[qid] = scorer.select(q, r1, QUOTA)

    # ================================================================
    # 逐位比对
    # ================================================================
    print("\n" + "=" * 78)
    print("  逐位比对（新框架 vs 旧产物）")
    print("=" * 78)
    cmp_rm3 = [qid for qid in qids
               if sel_rm3[qid] == rows79[qid]["rm3"]["selected_top5"]]
    cmp_ceqe = [qid for qid in qids
                if sel_ceqe[qid] == rows80[qid]["ceqe"]["selected_top5"]]
    cmp_scorer = [qid for qid in qids
                  if sel_scorer[qid] == rows79[qid]["qhead"]["selected_top5"]]
    check("RM3 top-5 逐位相同", len(cmp_rm3) == N, f"{len(cmp_rm3)}/{N}")
    check("CEQE top-5 逐位相同", len(cmp_ceqe) == N, f"{len(cmp_ceqe)}/{N}")
    check("scorer top-5 逐位相同", len(cmp_scorer) == N,
          f"{len(cmp_scorer)}/{N}")
    old_sel = {"RM3": lambda q: rows79[q]["rm3"]["selected_top5"],
               "CEQE": lambda q: rows80[q]["ceqe"]["selected_top5"],
               "scorer": lambda q: rows79[q]["qhead"]["selected_top5"]}
    new_sel = {"RM3": sel_rm3, "CEQE": sel_ceqe, "scorer": sel_scorer}
    for tag, miss in (("RM3", [q for q in qids if q not in cmp_rm3]),
                      ("CEQE", [q for q in qids if q not in cmp_ceqe]),
                      ("scorer", [q for q in qids if q not in cmp_scorer])):
        for qid in miss[:3]:
            print(f"      分歧例 [{tag}] {qid}: 旧 {old_sel[tag](qid)} | "
                  f"新 {new_sel[tag][qid]}")

    # ================================================================
    # 检查项复算
    # ================================================================
    print("\n" + "=" * 78)
    print("  检查项（新框架复算，期望 = 旧报告数值）")
    print("=" * 78)
    pre = runner.preprocessor
    kw_to_id = runner.sparse.keyword_to_id

    def stat(top5_of):
        n_lem = n_surf = n_digit = n_stop = n_frag = n_in_vs = n_short = 0
        for qid in qids:
            q, r1, ws = qmap[qid], r1_of[qid], top5_of[qid]
            lem_set = set(q.lemmas)
            surf = {t.text.lower() for t in pre.nlp(q.text)
                    if not t.is_space}
            n_lem += int(bool([w for w in ws if w in lem_set]))
            n_surf += int(bool([w for w in ws if w in surf]))
            n_digit += int(bool({w for w in ws
                                 if any(c.isdigit() for c in w)}))
            n_stop += int(bool({w for w in ws if w.lower() in STOP_WORDS}))
            n_frag += int(bool({w for w in ws
                                if not _VALID_TOKEN_RE.match(w)
                                or len(w) < 2}))
            n_in_vs += int(all(w in kw_to_id and w not in r1.seeds
                               for w in ws))
            n_short += int(len(ws) < QUOTA)
        return dict(lem=n_lem, surf=n_surf, digit=n_digit, stop=n_stop,
                    frag=n_frag, in_vs=n_in_vs, short=n_short)

    def stat_3b(top5_of):
        n_bad = n_tot = 0
        for qid in qids:
            r1 = r1_of[qid]
            cand_pages = dedup([pid for pid, _ in r1.dense_scores[:50]]
                               + [pid for pid, _ in r1.sparse_scores[:50]])
            sig_words: set = set()
            for pid in cand_pages:
                sig_words.update(kw for kw, _ in
                                 runner.page_keywords.get(pid, []))
            for w in top5_of[qid]:
                n_tot += 1
                if w not in sig_words:
                    n_bad += 1
        return n_bad, n_tot

    s_r = stat(sel_rm3)
    b_r, t_r = stat_3b(sel_rm3)
    check("RM3 检查1 query 原词", (s_r["lem"], s_r["surf"]) == (0, 2),
          f"lemma {s_r['lem']}/100、表层 {s_r['surf']}/100（期望 0/2）")
    check("RM3 检查2 数字/停用词/碎片",
          (s_r["digit"], s_r["stop"], s_r["frag"]) == (1, 0, 0),
          f"{s_r['digit']}/{s_r['stop']}/{s_r['frag']}（期望 1/0/0）")
    check("RM3 检查3 V\\S", s_r["in_vs"] == 100 and s_r["short"] == 0,
          f"{s_r['in_vs']}/100，不足 5 词 {s_r['short']}（期望 100/0）")
    check("RM3 检查3b 签名内", (b_r, t_r) == (0, 500),
          f"{b_r}/{t_r}（期望 0/500）")
    n_det_r = sum(1 for qid in qids if sel_rm3[qid] == sel_rm3_2[qid])
    check("RM3 检查5 确定性", n_det_r == 100, f"{n_det_r}/100")

    s_c = stat(sel_ceqe)
    b_c, t_c = stat_3b(sel_ceqe)
    check("CEQE 检查1 query 原词", (s_c["lem"], s_c["surf"]) == (0, 37),
          f"lemma {s_c['lem']}/100、表层 {s_c['surf']}/100（期望 0/37）")
    check("CEQE 检查2 数字/停用词/碎片",
          (s_c["digit"], s_c["stop"], s_c["frag"]) == (1, 2, 0),
          f"{s_c['digit']}/{s_c['stop']}/{s_c['frag']}（期望 1/2/0）")
    check("CEQE 检查3 V\\S", s_c["in_vs"] == 100 and s_c["short"] == 0,
          f"{s_c['in_vs']}/100，不足 5 词 {s_c['short']}（期望 100/0）")
    check("CEQE 检查3b 签名内", (b_c, t_c) == (0, 500),
          f"{b_c}/{t_c}（期望 0/500）")
    n_det_c = sum(1 for qid in qids if sel_ceqe[qid] == sel_ceqe_2[qid])
    check("CEQE 检查5 确定性", n_det_c == 100, f"{n_det_c}/100")

    ov_cr = sum(len(set(sel_ceqe[q]) & set(sel_rm3[q])) for q in qids) / N
    ov_cs = sum(len(set(sel_ceqe[q]) & set(sel_scorer[q])) for q in qids) / N
    ov_rs = sum(len(set(sel_rm3[q]) & set(sel_scorer[q])) for q in qids) / N
    check("检查6 三方 top-5 重合",
          (round(ov_cr, 2), round(ov_cs, 2), round(ov_rs, 2))
          == (2.65, 0.88, 0.84),
          f"CEQE×RM3={ov_cr:.2f} / CEQE×scorer={ov_cs:.2f} / "
          f"RM3×scorer={ov_rs:.2f}（期望 2.65/0.88/0.84）")

    print("\n" + "=" * 78)
    if FAIL:
        print(f"  ✗ 验收未通过（{len(FAIL)} 项）：{FAIL}")
        print("  排查顺序 = 三条硬约束：R 并集口径 / 批量版过滤 / ω 无 RRF 常数")
        return 1
    print("  ✓ 验收通过：三 selector top-5 与旧产物逐位一致，检查值复现")
    return 0


if __name__ == "__main__":
    sys.exit(main())
