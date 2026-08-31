"""第三步锚点验证：TermRelay-D + qexp(NewOnly) 三集复现 87.4 / 58.0 / 35.4。

锚（union + newonly All@10，3 种子 42/43/44 mean±std）：
  HotpotQA val 741   = 87.4 ± 0.2   (reports/exp56_hotpotqa_qexp_newonly.md:20)
  2Wiki dev 12576    = 58.0 ± 0.3   (reports/exp59_fulldev_union_qexp.md:28)
  MuSiQue dev 2417   = 35.4 ± 0.5   (reports/exp59_fulldev_union_qexp.md:59)
验收容差 ±0.1（同一批 ckpt/数据/管线，除 BGE 浮点外应近逐位）。

逐字对应的旧路径：
  hotpotqa ← 94_hotpotqa_qexp_newonly.py + diag_exp43_clean_recompute.build_seed_pools
  2wiki/musique ← diag_exp59_fulldev_union_qexp.py

关键口径（本次迁移已核实定案）：
- 特征 round1 = dense@10 ∪ sparse-lemma@10，运行时重建（hotpot 标签文件的
  round1_pages 落盘即同构造，K_ROUND1=10；不再读标签文件的 round1_pages）。
- Round1Builder 以 k_dense=50 / k_sparse=50 构建（h50 需要双路各 50；
  特征只取其中前 10）。
- 池 P_D（旧 u50/union）= dedup(h50 + σ50)，h 序在前；
  σ = sparse.retrieve(W1, top_k=100)，W1 = seeds 字母序 + 非种子 top-5。
- qexp = NewOnly：question + " " + 非种子选词（空则回退原查询）。
- ckpt：hotpot = warmstart_prf_p77/s{S}/ep{ep}.pt（exp77 干净协议重训；
  选点 = argmax dev_all，实为 dev All@5，logs/warmstart_prf_p77；
  回退 {42:5,43:3,44:2}）；xdata = warmstart_exp50_{ds}
  （选点 = argmax sel_all10）。ckpt 文件与内部键名不改。
  ⚠ hotpot 不得用 exp77 之前的 warmstart_prf_p39：2.72 常数在 741-val 上
  标定 = 评估集泄漏，论文面配置是 p77 + 2.740578（exp77 重标定/重训/重导，
  reports/exp77_step3_clean_retrain.md；拟合 5,998 train / 选点 666 dev /
  评估 741 val 三者互斥）。
- NormConstants：hotpot = (11.413, 0.8687, 2.740578)（exp77 HOTPOT_DEFAULTS，
  仅 c_sp 重标定，其余不动）；xdata = ckpt 根 split.json calibration 段
  （脚本注入 legacy_norm）。
- rerank：BGE 服务，chunk 64、top_k=10、normalize=True；正文 hotpot 取
  dev distractor context（pid=title），xdata 取 corpus.jsonl。

判据（逐种子参考值取自旧报告原数）：
  hotpotqa s42=87.7(ep5) s43=87.0(ep3) s44=87.3(ep2)   —— 单种子 ±0.2
         （exp77_step3_clean_retrain.md 逐种子新值，p77+2.740578；
          3 种子 mean 87.4±0.3）
  2wiki  s42=57.8(ep8)  s43=57.8(ep1)  s44=58.5(ep5)   —— 单种子 ±0.2
  musique s42=35.7(ep7) s43=35.7(ep5)  s44=34.7(ep8)   —— 单种子 ±0.2
  三种子全跑时：对均值锚 87.4/58.0/35.4 收紧 ±0.1

用法（wqrag conda 环境；需 BGE reranker HTTP 服务在跑）：
    D:/conda_envs/wqrag/python.exe scripts/verify_step3_anchors.py --dataset all
    D:/conda_envs/wqrag/python.exe scripts/verify_step3_anchors.py --dataset hotpotqa
    D:/conda_envs/wqrag/python.exe scripts/verify_step3_anchors.py --seeds 42,43,44   # 全种子
"""
from __future__ import annotations

import argparse
import json
import pickle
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

from termrelay.data.hotpotqa import (load_passage_texts,  # noqa: E402
                                     load_val_queries, passage_text)
from termrelay.data import musique, twowiki  # noqa: E402
from termrelay.eval.metrics import all_at_k  # noqa: E402
from termrelay.index.dense import DenseIndex  # noqa: E402
from termrelay.index.signatures import TextPreprocessor  # noqa: E402
from termrelay.index.sparse import SparseRetriever  # noqa: E402
from termrelay.pool.channel_a import ChannelAPool  # noqa: E402
from termrelay.query.expansion import NewOnly  # noqa: E402
from termrelay.rerank.bge_client import BGERerankerClient  # noqa: E402
from termrelay.retrieve.candidates import HybridCandidateGenerator  # noqa: E402
from termrelay.retrieve.hybrid import Round1Builder  # noqa: E402
from termrelay.select.features import NormConstants  # noqa: E402
from termrelay.select.scorer import BridgeTermScorer  # noqa: E402

# ---- wqrag 旧目录路径（迁移期间临时）----
WQ = Path("D:/工作/2026/07/wqrag")
MODEL_PATH = WQ / "models" / "all-MiniLM-L6-v2"
QUOTA = 5                       # 非种子额度（旧 nonseed_quota → n_terms）
ANCHORS = {"hotpotqa": 87.4, "2wiki": 58.0, "musique": 35.4}
# 逐种子参考值（旧报告原数）
PER_SEED_REF = {("hotpotqa", 42): 87.7, ("hotpotqa", 43): 87.0,
                ("hotpotqa", 44): 87.3,
                ("2wiki", 42): 57.8, ("2wiki", 43): 57.8, ("2wiki", 44): 58.5,
                ("musique", 42): 35.7, ("musique", 43): 35.7,
                ("musique", 44): 34.7}
CACHE_DIR = ROOT / "outputs" / ".cache_step3"


def pct(a: float, b: int) -> float:
    """旧 pct() 口径：a / max(b, 1) * 100.0。"""
    return a / max(b, 1) * 100.0


def hotpot_epoch(seed: int) -> int:
    """p77 metrics jsonl 的 dev_all argmax epoch（逐字同 dev_selected_epoch；
    exp77 重训选点与 p39 完全一致 {42:5,43:3,44:2}）。"""
    jf = WQ / "logs" / "warmstart_prf_p77" / f"metrics_s{seed}.jsonl"
    if jf.exists():
        recs = [json.loads(l) for l in open(jf, encoding="utf-8") if l.strip()]
        return int(max(recs, key=lambda r: r["dev_all"])["epoch"])
    return {42: 5, 43: 3, 44: 2}[seed]   # exp77 报告回退值


def xdata_epoch(ckpt_root: Path, seed: int) -> int:
    """argmax sel_all10（逐字同 diag_exp59.select 逻辑）。"""
    mf = ckpt_root / f"metrics_s{seed}.jsonl"
    epochs = [json.loads(l) for l in
              mf.read_text(encoding="utf-8").splitlines() if l.strip()]
    return int(np.argmax([x["sel_all10"] for x in epochs])) + 1


def load_page_keywords(path: Path) -> dict:
    out: dict[str, list[tuple[str, float]]] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                e = json.loads(line)
                out[e["passage_id"]] = list(zip(e["keywords"], e["scores"]))
    return out


def rerank_cached(client, tag: str, pools_q: dict, q_of: dict,
                  text_of, top_k: int = 10) -> dict:
    """chunk-64 批量 rerank，带 pickle 缓存（逐字同旧 rerank_tag 结构）。"""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ck = CACHE_DIR / f"{tag}_k{top_k}.pkl"
    cached = {}
    if ck.exists():
        with open(ck, "rb") as f:
            cached = pickle.load(f)
    need = [q for q in pools_q if q not in cached]
    if need:
        for s in tqdm(range(0, len(need), 64), desc=f"rerank {tag}",
                      mininterval=1.0):
            batch = need[s:s + 64]
            res = client.rerank_batch(
                queries=[q_of[q] for q in batch],
                passages_list=[[text_of(pid) for pid in pools_q[q]]
                               for q in batch],
                top_k=min(top_k, max(len(pools_q[q]) for q in batch)))
            for q, hs in zip(batch, res):
                cached[q] = [pools_q[q][h["index"]] for h in hs]
        with open(ck, "wb") as f:
            pickle.dump(cached, f)
    else:
        print(f"    rerank 缓存命中: {ck.name}")
    return {q: cached[q][:top_k] for q in pools_q}


def run_dataset(ds: str, client: BGERerankerClient, device: str,
                model, encode, seeds=(42,)) -> dict:
    pre = TextPreprocessor()

    # ---------- 数据集专属装载 ----------
    if ds == "hotpotqa":
        sparse = SparseRetriever.load("E:/wqrag_indices/sparse")
        dense = DenseIndex.load("E:/wqrag_indices/page_text_faiss")
        page_keywords = load_page_keywords(
            WQ / "data/processed/keywords/page_keywords.jsonl")
        queries = load_val_queries(
            WQ / "checkpoints/warmstart_prf_p33/val_query_ids.json",
            WQ / "data/processed/pseudo_labels/dev_distractor_prf_v3.jsonl",
            pre)
        entries = {}
        with open(WQ / "data/processed/pseudo_labels/dev_distractor_prf_v3.jsonl",
                  encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and "_pl_meta" not in line:
                    e = json.loads(line)
                    entries[e["query_id"]] = e
        texts = load_passage_texts(WQ / "data/raw/hotpot_dev_distractor.json")
        text_of = lambda pid: passage_text(texts, pid)  # noqa: E731
        ckpt_root = WQ / "checkpoints" / "warmstart_prf_p77"
        # exp77 干净协议常数：仅 c_sp 由 741-val 标定(2.72)改为
        # 5,998-train 标定(2.740578)，其余不动（HOTPOT_DEFAULTS 逐字）
        norm = NormConstants(c_idf=11.413, c_kb=0.8687, c_sp=2.740578)
        epoch_of = hotpot_epoch

        def gold_of(qid):
            return entries[qid]["target_passage_ids"]

        def hit_of(pids, qid):
            return all_at_k(pids, entries[qid]["target_passage_ids"], 10), \
                all_at_k(pids, entries[qid]["target_passage_ids"], 5)
    else:
        sparse = SparseRetriever.load(f"E:/wqrag_indices/{ds}/sparse")
        dense = DenseIndex.load(f"E:/wqrag_indices/{ds}/dense_page")
        page_keywords = load_page_keywords(
            WQ / f"data/processed/{ds}/page_keywords.jsonl")
        pid2text, pid2title = {}, {}
        with open(WQ / f"data/processed/{ds}/corpus.jsonl",
                  encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    e = json.loads(line)
                    pid2text[e["pid"]] = e["text"]
                    pid2title[e["pid"]] = e["title"]
        if ds == "2wiki":
            entries = {}
            queries = twowiki.load_dev_queries(
                WQ / "data/processed/2wiki/dev_queries.jsonl", pre)
            with open(WQ / "data/processed/2wiki/dev_queries.jsonl",
                      encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        e = json.loads(line)
                        entries[e["query_id"]] = e
        else:
            entries = {}
            queries = musique.load_dev_queries(
                WQ / "data/processed/musique/dev_queries.jsonl", pre)
            with open(WQ / "data/processed/musique/dev_queries.jsonl",
                      encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        e = json.loads(line)
                        entries[e["query_id"]] = e
        text_of = lambda pid: pid2text.get(pid, "")  # noqa: E731
        ckpt_root = WQ / "checkpoints" / f"warmstart_exp50_{ds}"
        cal = json.loads((ckpt_root / "split.json")
                         .read_text(encoding="utf-8"))["calibration"]
        norm = NormConstants(c_idf=cal["IDF_MAX"], c_kb=cal["KB_CORPUS_MAX"],
                             c_sp=cal["SPARSE_LOG1P_DIV"])
        epoch_of = lambda seed: xdata_epoch(ckpt_root, seed)  # noqa: E731

        def gold_of(qid):
            if ds == "2wiki":
                return twowiki.gold_titles(entries[qid], pid2title)
            return musique.gold_pids(entries[qid])

        def hit_of(pids, qid):
            gold = gold_of(qid)
            if ds == "2wiki":
                return twowiki.hit_at_k(pids, gold, pid2title, 10), \
                    twowiki.hit_at_k(pids, gold, pid2title, 5)
            return musique.hit_at_k(pids, gold, 10), \
                musique.hit_at_k(pids, gold, 5)

    n = len(queries)
    print("=" * 90)
    print(f"  {ds} — TermRelay-D + qexp(NewOnly)，n = {n}，seeds = {seeds}")
    print(f"  ckpt: {ckpt_root}   NormConstants: c_idf={norm.c_idf:.4f} "
          f"c_kb={norm.c_kb:.4f} c_sp={norm.c_sp:.4f}")
    print("=" * 90)

    # ---------- 查询编码（一次批量，同旧 batch_size=128）----------
    q_embs = encode([q.text for q in queries], batch_size=128)
    for i, q in enumerate(queries):
        q.emb = np.asarray(q_embs[i], dtype=np.float32)

    # ---------- 组件 ----------
    round1_builder = Round1Builder(sparse=sparse, dense=dense,
                                   sbert_model=model,
                                   k_dense=50, k_sparse=50)
    cand_gen = HybridCandidateGenerator(
        dense_page_index=dense, sparse_retriever=sparse,
        page_keywords=page_keywords, sbert_model=model, preprocessor=pre,
        top_k_dense=50, top_k_sparse=50)
    pool_builder = ChannelAPool(sparse=sparse, tier="d")
    newonly = NewOnly()

    per_seed = {}
    for seed in seeds:
        ep = epoch_of(seed)
        print(f"\n  --- seed {seed} / ep{ep} ---")
        scorer = BridgeTermScorer.from_checkpoint(
            str(ckpt_root / f"s{seed}" / f"ep{ep}.pt"),
            legacy_norm=norm).to(device)
        scorer.attach(candidate_builder=cand_gen, sparse=sparse,
                      page_keywords=page_keywords, encode=encode,
                      device=device, max_candidates=100)

        pools, qtexts = {}, {}
        for q in tqdm(queries, desc=f"W1+union s{seed}", mininterval=1.0):
            r1 = round1_builder.build(q)
            terms = scorer.select(q, r1, k=QUOTA)
            pools[q.qid] = pool_builder.build(q, r1, terms)
            qtexts[q.qid] = newonly.build(q, terms, r1.seeds)

        # 缓存键：hotpot 带 p77 标记（与旧 p39 时代的缓存隔离）；
        # xdata 配置未变，沿用原键保缓存命中
        tag = f"step3_newonly_union_{ds}_p77_s{seed}" if ds == "hotpotqa" \
            else f"step3_newonly_union_{ds}_s{seed}"
        ranked = rerank_cached(client, tag, pools, qtexts, text_of, top_k=10)
        h10s, h5s = [], []
        for q in queries:
            h10, h5 = hit_of(ranked[q.qid], q.qid)
            h10s.append(h10)
            h5s.append(h5)
        per_seed[seed] = {"ep": ep,
                          "a10": pct(sum(h10s), len(h10s)),
                          "a5": pct(sum(h5s), len(h5s))}
        print(f"  union+qexp(newonly): All@10 = {per_seed[seed]['a10']:.1f},"
              f" All@5 = {per_seed[seed]['a5']:.1f} (n={len(h10s)})")

    a10 = np.array([per_seed[s]["a10"] for s in seeds])
    a5 = np.array([per_seed[s]["a5"] for s in seeds])
    got = float(a10.mean())
    if len(seeds) == 1:
        # 单种子：优先对旧报告的逐种子原数（±0.2）；hotpot 无逐种子 @10，
        # 对均值锚放宽 ±0.5
        ref = PER_SEED_REF.get((ds, seeds[0]))
        if ref is None:
            ref, tol = ANCHORS[ds], 0.5
        else:
            tol = 0.2
    else:
        ref, tol = ANCHORS[ds], 0.1
    ok = abs(got - ref) <= tol
    label = f"{len(seeds)} 种子 mean±std" if len(seeds) > 1 \
        else f"单种子 s{seeds[0]}"
    print(f"\n  == {ds} 汇总（{label}）==")
    print(f"  union+qexp(newonly) All@10 = {a10.mean():.1f}"
          + (f" ± {a10.std():.1f}" if len(seeds) > 1 else "")
          + f"   参考 = {ref}（±{tol}）")
    print(f"  union+qexp(newonly) All@5  = {a5.mean():.1f}"
          + (f" ± {a5.std():.1f}" if len(seeds) > 1 else ""))
    print(f"  {'✓ PASS' if ok else '⚠ FAIL'}：|{got:.1f} − {ref}| "
          f"{'≤' if ok else '>'} {tol}")
    return {"ds": ds, "per_seed": per_seed, "mean10": got, "ref": ref,
            "ok": ok}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset",
                    choices=["hotpotqa", "2wiki", "musique", "all"],
                    default="all")
    ap.add_argument("--seeds", default="42",
                    help="逗号分隔；默认只跑 42（省时），全量 --seeds 42,43,44")
    args = ap.parse_args()
    seeds = tuple(int(s) for s in args.seeds.split(","))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(str(MODEL_PATH), device=device)

    def encode(texts, batch_size=4096):
        return model.encode(texts, batch_size=batch_size,
                            convert_to_numpy=True, normalize_embeddings=True,
                            show_progress_bar=False).astype(np.float32)

    client = BGERerankerClient()
    client.health()

    datasets = ["hotpotqa", "2wiki", "musique"] if args.dataset == "all" \
        else [args.dataset]
    results = [run_dataset(ds, client, device, model, encode, seeds)
               for ds in datasets]

    print("\n" + "=" * 90)
    print("  总结")
    print("=" * 90)
    all_ok = True
    for r in results:
        print(f"  {r['ds']:<10s} All@10 {r['mean10']:.1f}（参考 {r['ref']}）"
              f" → {'PASS' if r['ok'] else 'FAIL'}")
        all_ok = all_ok and r["ok"]
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
