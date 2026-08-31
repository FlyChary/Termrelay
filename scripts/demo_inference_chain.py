"""单条数据的 BridgeTermScorer 完整推理链 demo（定性展示，论文用）。

对某数据集的一条 query，逐步展示推理链的每一步：
  STEP 0  query / gold 靶页
  STEP 1  seeds（query lemmas ∩ 词表）
  STEP 2  候选词表（hybrid K=10 → 签名并集 / cand_gen → top-100）
  STEP 3  BridgeTermScorer 对非种子词打分 → 排序 → top-5
  STEP 4  最终词表 = seeds 字母序 ∪ top-5（--vocab full）或仅 seeds（--vocab lemma，通道 A 关）
  STEP 5  sparse 检索 top 页
  STEP 6  池构造（tier_s / tier_d）
  STEP 7  rerank query（bare vs newonly）
  STEP 8  rerank → top 页（BGE reranker-v2-m3）
  STEP 9  与 gold 对比（hit / miss）

checkpoint（与 verify_step3_anchors 同谱系，EvalRunner 内置）：
  hotpotqa → warmstart_prf_p77（exp77 干净协议，c_sp=2.740578）
  2wiki    → warmstart_exp50_2wiki
  musique  → warmstart_exp50_musique

命名对应（wqrag → termrelay）：
  QHead→BridgeTermScorer；m45→tier_s；union→tier_d；
  W1→(seeds 字母序 + 非种子分数序)；--vocab 控制通道 A，--qexp 控制通道 B。

用法（wqrag conda 环境；需 BGE reranker HTTP 服务在跑）：
    D:/conda_envs/wqrag/python.exe scripts/demo_inference_chain.py --dataset musique --list
    D:/conda_envs/wqrag/python.exe scripts/demo_inference_chain.py --dataset musique --idx 0
    D:/conda_envs/wqrag/python.exe scripts/demo_inference_chain.py --dataset 2wiki --qid <query_id>
    D:/conda_envs/wqrag/python.exe scripts/demo_inference_chain.py --dataset musique --idx 3 \\
        --budget tier_d --qexp newonly --no-rerank

通道 A × 通道 B 的 2x2 对照（--vocab 控制 A，--qexp 控制 B）：
    --vocab lemma --qexp none      A 关 B 关（基线）
    --vocab lemma --qexp newonly   A 关 B 开
    --vocab full  --qexp none      A 开 B 关
    --vocab full  --qexp newonly   A 开 B 开（完整配方）
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from termrelay.eval.runner import EvalRunner  # noqa: E402
from termrelay.pool.channel_a import ChannelAPool  # noqa: E402
from termrelay.query.expansion import Bare, NewOnly  # noqa: E402
from termrelay.rerank.bge_client import BGERerankerClient  # noqa: E402
from termrelay.select.features import round1_feature_pages  # noqa: E402

QUOTA = 5
SEP = "─" * 88


def p(*a) -> None:
    print(" ".join(str(x) for x in a), flush=True)


def dedup(pids):
    out, seen = [], set()
    for x in pids:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def scorer_rank_full(runner, scorer, q, r1, cands, device):
    """对 cands 逐词打分（非种子词按分降序的完整列表 + 分数）。

    复用 scorer 已 attach 的 candidate_builder / feature_ctx / encode（与
    scorer.select 完全同一套运行期依赖与 forward），保证展示分与真实选词
    逐位一致。返回 (ranked, scores)。
    """
    with torch.no_grad():
        w_emb = np.asarray(runner.encode(list(cands)), dtype=np.float32)
        r1_pages = round1_feature_pages(r1)
        kw_to_emb = dict(zip(cands, w_emb))
        q_emb = np.asarray(q.emb, dtype=np.float32)
        feats = scorer.feature_ctx.word_features(cands, r1_pages, q_emb,
                                                 kw_to_emb)
        qt = torch.from_numpy(q_emb).unsqueeze(0).to(device)
        ct = torch.from_numpy(w_emb).unsqueeze(0).to(device)
        wt = torch.from_numpy(feats).unsqueeze(0).to(device)
        logits = scorer.forward(qt, ct, wt).squeeze(0)
    keep = [j for j, w in enumerate(cands) if w not in r1.seeds]
    if not keep:
        return [], np.array([], dtype=np.float64)
    sub = logits[torch.tensor(keep, device=device)]
    order = torch.argsort(sub, descending=True).cpu().tolist()
    ranked = [cands[keep[j]] for j in order]
    scores = sub.cpu().numpy()[order].astype(np.float64)
    return ranked, scores


def gold_ranks(pids, gold_set, pid2title, gold_is_title):
    """返回 {gold_key: 名次(1-based)}；未出现的不在字典里。"""
    out = {}
    for i, pid in enumerate(pids, 1):
        key = pid2title.get(pid, pid) if gold_is_title else pid
        if key in gold_set and key not in out:
            out[key] = i
    return out


def show_gold_ranks(pids, gold_set, pid2title, gold_is_title, n_total, label):
    """打印每个 gold 靶页在给定排序中的名次；返回名次字典。"""
    gr = gold_ranks(pids, gold_set, pid2title, gold_is_title)
    p(f"  {label}:")
    for key in sorted(gold_set):
        t = (key if gold_is_title else pid2title.get(key, key))[:42]
        r = gr.get(key)
        p(f"      ★ {t:<45}{'#' + str(r) if r else f'未进 top-{n_total}'}")
    return gr


def pick_query(queries, entries, qid=None, idx=None, list_n=15, hop=None):
    """按 qid / idx 选一条；无参或 --list 列出候选后退出。"""
    def axis_of(e):
        if e.get("type"):
            return e["type"]
        if e.get("n_hops") is not None:
            return f"{e['n_hops']}hop"
        return ""

    # 完整 qid
    if qid:
        for i, q in enumerate(queries):
            if q.qid == qid:
                return i, q
        hits = [(i, q) for i, q in enumerate(queries) if qid in q.qid]
        if len(hits) == 1:
            return hits[0]
        if hits:
            p(f"  --qid {qid} 匹配到 {len(hits)} 条,请用完整 query_id:")
            for i, q in hits[:10]:
                p(f"    [{i}] {q.qid}  {q.text[:60]}")
            raise SystemExit(1)
        raise SystemExit(f"未找到 query_id={qid};用 --list 看可用 query")
    # --idx:数字当索引;非数字当 query_id(完整或部分匹配)
    if idx is not None:
        try:
            idx = int(idx)
        except (ValueError, TypeError):
            return pick_query(queries, entries, qid=str(idx), list_n=list_n)
        if idx >= len(queries) or idx < 0:
            raise SystemExit(f"--idx {idx} 超出范围(n={len(queries)})")
        return idx, queries[idx]
    # 默认列出一批候选(--hop 时按 hop 过滤,索引保持全局可用 --idx)
    if hop is not None:
        sub = [(i, q) for i, q in enumerate(queries)
               if entries.get(q.qid, {}).get("n_hops") == hop]
        p(f"  可用 query({hop}hop,共 {len(sub)} 条,前 {list_n} 条;"
          f"索引为全局索引):")
        for i, q in sub[:list_n]:
            ax = axis_of(entries.get(q.qid, {}))
            p(f"    [{i}] {q.qid}  ({ax})  {q.text[:70]}")
        raise SystemExit("请用 --idx N 或 --qid <id> 指定一条")
    p("  可用 query(前 %d 条):" % list_n)
    for i, q in enumerate(queries[:list_n]):
        ax = axis_of(entries.get(q.qid, {}))
        p(f"    [{i}] {q.qid}  ({ax})  {q.text[:70]}")
    raise SystemExit("请用 --idx N 或 --qid <id> 指定一条")


def demo_xdata(ds, runner, q, budget, qexp_mode, use_rerank, seed,
               vocab_mode="full"):
    device = runner.device
    sparse = runner.sparse
    pid2title = getattr(runner, "pid2title", {})   # hotpot 无 pid2title → {}
    text_of = runner.text_of                        # rerank 正文（xdata=corpus / hotpot=distractor）

    # gold
    if ds == "2wiki":
        from termrelay.data import twowiki
        gold_titles = twowiki.gold_titles(runner.entries[q.qid], pid2title)
        gold_set = set(gold_titles)
        gold_is_title = True
    else:
        gold_pids = list(runner.gold_of(q.qid))
        gold_set = set(gold_pids)
        gold_titles = [pid2title.get(x, x) for x in gold_pids]
        gold_is_title = False

    entry = runner.entries.get(q.qid, {})
    p(SEP)
    p(f"  STEP 0:Query 与 gold 靶页   [{ds} / {q.qid}]")
    p(SEP)
    p(f"  Question : {q.text}")
    p(f"  Answer   : {entry.get('answer', '—')}")
    ax = entry.get("type") or (str(entry["n_hops"]) + "hop"
                               if entry.get("n_hops") else "")
    p(f"  type/hop : {ax or '—'}")
    p(f"  Gold 靶页({len(gold_titles)}):")
    for t in gold_titles:
        p(f"      ★ {t}")

    # ckpt / 选点
    scorer, ep = runner.load_scorer(seed)
    p(f"\n  ckpt: {Path(runner.spec['ckpt_root']).name} s{seed}/ep{ep}"
      f"  （谱系 {runner.lineage(seed, ep)}）")

    round1 = runner.round1_builder.build(q)
    seeds = sorted(round1.seeds)

    # STEP 1: seeds
    p("\n" + SEP)
    p("  STEP 1:Seeds(query lemmas ∩ 词表)")
    p(SEP)
    p(f"  query lemmas({len(q.lemmas)}): {q.lemmas}")
    p(f"  seeds(在词表,{len(seeds)}): {seeds}")

    # STEP 2: 候选词表
    p("\n" + SEP)
    p("  STEP 2:候选词表(hybrid K=10 → cand_gen top-100)")
    p(SEP)
    # 复用 scorer 已 attach 的候选生成器(50/50,同 load_scorer),截 top-100 ——
    # 与 scorer.select 内部同一候选源,保证展示 top-5 与真实选词逐位一致。
    # （旧 docstring 的 "K=10" 系笔误,实际 cg_cfg = 50/50,按实际行为复现）
    cands, _ = scorer.candidate_builder.generate(q.text)
    cands = cands[:100]
    p(f"  候选词数: {len(cands)}")

    # STEP 3: 打分
    p("\n" + SEP)
    p(f"  STEP 3:BridgeTermScorer 对非种子词打分 → top-{QUOTA}")
    p(SEP)
    ranked, scores = scorer_rank_full(runner, scorer, q, round1, cands,
                                      device)
    p(f"  {'rank':<5}{'词':<28}{'scorer 分':<12}")
    for i, (w, s) in enumerate(zip(ranked[:15], scores[:15])):
        mark = " ← top-5" if i < QUOTA else ""
        p(f"  {i + 1:<5}{w:<28}{s:<12.4f}{mark}")

    top5 = ranked[:QUOTA]
    # 非种子 top-5（分数降序）：scorer 选词 / 通道 B qexp 共用,与 scorer.select 一致
    sel_terms = ranked[:QUOTA]
    # 通道 A 的 σ 通道 W1 = seeds 字母序 + (vocab=full 时的)非种子 top-5;
    # vocab=lemma 时 W1 = seeds only(通道 A 关)。池构造喂 terms 即此开关。
    a_terms = sel_terms if vocab_mode == "full" else []
    final_words = dedup(seeds + a_terms)
    p("\n" + SEP)
    p(f"  STEP 4:最终词表(vocab = {vocab_mode})")
    p(SEP)
    p(f"  seeds({len(seeds)}): {seeds}")
    if vocab_mode == "lemma":
        p(f"  top-{QUOTA} 非种子(已算出,但不进词表): {top5}")
        p("  → 通道 A 关闭:sparse 词表 = seeds only")
    else:
        p(f"  top-{QUOTA} 非种子: {top5}")
    p(f"  最终词表({len(final_words)}): {final_words}")

    # STEP 5: sparse 检索
    p("\n" + SEP)
    p("  STEP 5:sparse 检索(Σ idf×kb,top 页)")
    p(SEP)
    sp = sparse.retrieve(final_words, top_k=50)
    p(f"  {'rank':<5}{'pid':<45}{'score':<10}")
    for i, r in enumerate(sp[:10]):
        t = pid2title.get(r.passage_id, r.passage_id)[:42]
        p(f"  {i + 1:<5}{t:<45}{r.score:<10.3f}")
    sp_deep = [r.passage_id for r in sparse.retrieve(final_words, top_k=500)]
    show_gold_ranks(sp_deep, gold_set, pid2title, gold_is_title, 500,
                    "gold 靶页在 sparse 排序中的名次")

    # STEP 6: 池构造
    p("\n" + SEP)
    p(f"  STEP 6:池构造(budget = {budget})")
    p(SEP)
    pool_builder = ChannelAPool(sparse=sparse, tier=budget[-1])  # tier_s→'s', tier_d→'d'
    pool = pool_builder.build(q, round1, a_terms)
    p(f"  {budget} 池页数: {len(pool)}")
    pool_keys = {pid2title.get(x, x) if gold_is_title else x for x in pool}
    p("  gold 靶页是否在池内:")
    for key in sorted(gold_set):
        t = (key if gold_is_title else pid2title.get(key, key))[:42]
        p(f"      ★ {t:<45}{'在池内' if key in pool_keys else '不在池内'}")
    # round1 首召回名次:不在池内也能看 hybrid 排名（两路都没进 top-50 → 未进）
    show_gold_ranks(round1.pages, gold_set, pid2title, gold_is_title,
                    len(round1.pages),
                    "gold 靶页在 round1 首召回(hybrid 并集)中的名次")

    # STEP 7: rerank query
    p("\n" + SEP)
    p(f"  STEP 7:rerank query(qexp = {qexp_mode})")
    p(SEP)
    if qexp_mode == "newonly":
        qb = NewOnly()
        p(f"  rerank query = question + 非种子 top-{QUOTA}(newonly)")
    else:
        qb = Bare()
        p("  rerank query = question(bare)")
    rq = qb.build(q, sel_terms, round1.seeds)
    p(f"  \"{rq}\"")

    # STEP 8: rerank
    p("\n" + SEP)
    p("  STEP 8:rerank(bge-reranker-v2-m3)→ top 页")
    p(SEP)
    if not use_rerank:
        p("  (--no-rerank:跳过)")
        ranked_pids = pool[:10]
    else:
        client = BGERerankerClient()
        client.health()
        res = client.rerank_batch(
            queries=[rq],
            passages_list=[[text_of(pid) for pid in pool]],
            top_k=len(pool))[0]
        ranked_pids = [pool[h["index"]] for h in res]
        scores_r = [h["score"] for h in res]
        p(f"  {'rank':<5}{'pid':<45}{'score':<10}")
        for i, (pid, sc) in enumerate(zip(ranked_pids[:10], scores_r[:10])):
            t = pid2title.get(pid, pid)[:42]
            p(f"  {i + 1:<5}{t:<45}{sc:<10.3f}")
        show_gold_ranks(ranked_pids, gold_set, pid2title, gold_is_title,
                        len(pool), "gold 靶页在重排后的名次")

    # STEP 9: gold 对比
    p("\n" + SEP)
    p("  STEP 9:与 gold 对比")
    p(SEP)
    top_titles = {pid2title.get(x, x) for x in ranked_pids[:10]}
    if gold_is_title:
        hits = [t for t in gold_set if t in top_titles]
        all_hit = len(hits) == len(gold_set)
    else:
        hits = [g for g in gold_set if g in set(ranked_pids[:10])]
        all_hit = len(hits) == len(gold_set)
    p(f"  gold({len(gold_set)}):{sorted(gold_titles)}")
    p(f"  top-10 命中({len(hits)}/{len(gold_set)}):"
      f"{[pid2title.get(x, x) for x in hits] if not gold_is_title else hits}")
    p(f"  All@10 {'✓ HIT' if all_hit else '✗ MISS'}")
    p(SEP)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["hotpotqa", "2wiki", "musique"],
                    required=True)
    ap.add_argument("--qid", type=str, default=None)
    ap.add_argument("--idx", type=str, default=None,
                    help="数字 = 索引;非数字 = 当 query_id(支持部分匹配)")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--hop", type=int, default=None,
                    help="--list 时按 hop 过滤(musique:2/3/4)")
    ap.add_argument("--budget", choices=["tier_s", "tier_d"], default="tier_s",
                    help="tier_s = 旧 m45(浅);tier_d = 旧 union(深)")
    ap.add_argument("--qexp", choices=["none", "newonly"], default="newonly")
    ap.add_argument("--vocab", choices=["full", "lemma"], default="full",
                    help="full = seeds ∪ scorer top-5(通道 A 开);"
                         "lemma = 仅 seeds(通道 A 关,对照用)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--n-list", type=int, default=15)
    args = ap.parse_args()

    runner = EvalRunner(args.dataset)
    runner.encode_queries()

    if args.list or (args.qid is None and args.idx is None):
        pick_query(runner.queries, runner.entries,
                   list_n=args.n_list, hop=args.hop)
        return
    idx, q = pick_query(runner.queries, runner.entries,
                        qid=args.qid, idx=args.idx)
    demo_xdata(args.dataset, runner, q, args.budget, args.qexp,
               not args.no_rerank, args.seed, args.vocab)


if __name__ == "__main__":
    main()
