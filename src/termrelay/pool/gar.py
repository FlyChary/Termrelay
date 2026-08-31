"""GAR 语料图扩池（HotpotQA 基线，Table 3 头对头对照）。

逐字迁自 diag_exp46_gar.py（建图 + 批式 GAR），参照实现 =
pyterrier_adaptive（GAR 官方，CIKM'22 MacAvaney et al.）；BM25Index
逐字迁自 diag_exp42_sentence_oracle.py。

要点（与参考实现对齐的机制注记）：
- 两图：BM25 图（正文 doc-as-query，Okapi k1=1.2 / b=0.75）与
  SBERT 图（页向量 L2 归一，IP=cos），图度 k=8（论文 k≥6 稳健）；
- 批式 GAR：跨 query 锁步，b=16 一页批打分（打分器 = BGE reranker），
  initial 侧（seed 池按序）与 frontier 侧（图邻居）交替取批；
- minscore = 已见最低分，前沿扩展受「不低于当前前沿最低分 / 预算未尽」
  门限约束；minscore 只降不升（同参考实现）；
- 预算 c = 打分页总数（47/111 对齐 m45 46.8 / union 110.7 页）；
- backfill：预算未尽时未打分初始页按原序回填。

迁移期间图缓存复用旧目录 data/processed/pseudo_labels/.cache/
exp46_graph_{bm25,sbert}_k8.pkl（建图 12min，无必要不重建）。
"""

from __future__ import annotations

import pickle
import re
import time
from pathlib import Path
from typing import Callable, Dict, List

import numpy as np
from scipy.sparse import csr_matrix
from tqdm import tqdm

K_GRAPH = 8            # 图度 k（论文 k≥6 稳健）
B_BATCH = 16           # 批大小 b（论文 b≤128 稳健）
BUDGETS = (47, 111)    # c = 打分页总预算（对齐 m45 46.8 / union 110.7）
CHUNK_Q = 64           # 每 HTTP 批最多 query 数（≤1024 对）

TOK_RE = re.compile(r"[a-z0-9]+")


class BM25Index:
    """Okapi BM25（k1=1.2, b=0.75）——逐字同 diag_exp42_sentence_oracle。"""

    def __init__(self, ids: List[str], W: csr_matrix, idf: np.ndarray,
                 vocab: Dict[str, int]) -> None:
        self.ids, self.W, self.idf, self.vocab = ids, W, idf, vocab

    @classmethod
    def build(cls, ids: List[str], texts: List[str], k1: float = 1.2,
              b: float = 0.75) -> "BM25Index":
        vocab: Dict[str, int] = {}
        rows_, cols_, data_, dl = [], [], [], np.zeros(len(ids),
                                                       dtype=np.float64)
        for d, t in enumerate(tqdm(texts, desc="BM25 tokenize",
                                   mininterval=1.0)):
            toks = TOK_RE.findall(t.lower())
            dl[d] = len(toks)
            tf: Dict[str, int] = {}
            for tok in toks:
                tf[tok] = tf.get(tok, 0) + 1
            for tok, c in tf.items():
                vocab.setdefault(tok, len(vocab))
                rows_.append(d)
                cols_.append(vocab[tok])
                data_.append(float(c))
        V, D = len(vocab), len(ids)
        tf_m = csr_matrix((data_, (rows_, cols_)), shape=(D, V),
                          dtype=np.float32)
        avgdl = max(float(dl.mean()), 1.0)
        norm = 1.0 - b + b * dl / avgdl
        coo = tf_m.tocoo()
        w_data = coo.data * (k1 + 1.0) / (coo.data + k1 * norm[coo.row])
        W = csr_matrix((w_data.astype(np.float32), (coo.row, coo.col)),
                       shape=(D, V))
        df = np.bincount(cols_, minlength=V).astype(np.float64)
        idf = np.log((D - df + 0.5) / (df + 0.5) + 1.0).astype(np.float32)
        return cls(list(ids), W, idf, vocab)

    def query(self, text: str, top_k: int) -> List[str]:
        toks = {t for t in TOK_RE.findall(text.lower()) if t in self.vocab}
        if not toks:
            return []
        idx = np.asarray([self.vocab[t] for t in toks], dtype=np.int64)
        sc = np.asarray(self.W[:, idx].dot(self.idf[idx])).ravel()
        k = min(top_k, len(self.ids))
        part = np.argpartition(-sc, k - 1)[:k]
        part = part[np.argsort(-sc[part])]
        return [self.ids[i] for i in part if sc[i] > 0.0]

    def save(self, path: Path) -> None:
        with open(path, "wb") as f:
            pickle.dump({"ids": self.ids, "W": self.W, "idf": self.idf,
                         "vocab": self.vocab}, f)

    @classmethod
    def load(cls, path: Path) -> "BM25Index":
        with open(path, "rb") as f:
            d = pickle.load(f)
        return cls(d["ids"], d["W"], d["idf"], d["vocab"])


# ----------------------------------------------------------------------
# 建图（缓存同旧 exp46 pkl 格式，可直接读旧缓存）
# ----------------------------------------------------------------------
def build_graph_bm25(bm: BM25Index, dense, k: int, cache_dir: Path,
                     text_of: Callable[[str], str]) -> dict:
    """BM25 图：每页正文当 query，top-(k+1) 去自身。边 = dense 全局行号。"""
    ck = Path(cache_dir) / f"exp46_graph_bm25_k{k}.pkl"
    if ck.exists():
        with open(ck, "rb") as f:
            return pickle.load(f)
    t0 = time.perf_counter()
    d2r = dense._id_to_idx
    rows_of = [d2r[pid] for pid in bm.ids]   # bm 页 → 全局行
    N = len(bm.ids)
    W, idf, vocab = bm.W, bm.idf, bm.vocab
    edges = np.zeros((N, k), dtype=np.int32)
    weights = np.zeros((N, k), dtype=np.float32)
    text_map = {pid: text_of(pid) for pid in tqdm(
        bm.ids, desc="BM25 图文本", mininterval=1.0)}
    for d in tqdm(range(N), desc="BM25 图 doc-as-query", mininterval=1.0):
        edges[d] = d                      # 不足 k 邻居的槽位补自环（参考实现同）
        toks = {t for t in TOK_RE.findall(text_map[bm.ids[d]].lower())
                if t in vocab}
        if not toks:
            continue
        idx = np.asarray([vocab[t] for t in toks], dtype=np.int64)
        sc = np.asarray(W[:, idx].dot(idf[idx])).ravel()
        kk = min(k + 1, N)
        part = np.argpartition(-sc, kk - 1)[:kk]
        part = part[np.argsort(-sc[part])]
        part = part[part != d][:k]
        edges[d, :len(part)] = np.asarray(
            [rows_of[int(x)] for x in part], dtype=np.int32)
        weights[d, :len(part)] = sc[part].astype(np.float32)
    g = {"kind": "bm25", "k": k, "ids": list(dense.ids),
         "edges": edges, "weights": weights,
         "build_seconds": time.perf_counter() - t0,
         "mean_nbr_weight": float(weights[weights > 0].mean())}
    with open(ck, "wb") as f:
        pickle.dump(g, f)
    g["size_bytes"] = ck.stat().st_size
    return g


def build_graph_sbert(dense, k: int, cache_dir: Path) -> dict:
    """SBERT 图：页向量（L2 归一，IP=cos）全库 search k+1 去自身。"""
    ck = Path(cache_dir) / f"exp46_graph_sbert_k{k}.pkl"
    if ck.exists():
        with open(ck, "rb") as f:
            return pickle.load(f)
    t0 = time.perf_counter()
    idx = dense.faiss_index
    N = idx.ntotal
    assert N == len(dense.ids)
    E = np.ascontiguousarray(idx.reconstruct_n(0, N), dtype=np.float32)
    scores, I = idx.search(E, k + 1)
    edges = np.zeros((N, k), dtype=np.int32)
    weights = np.zeros((N, k), dtype=np.float32)
    for i in tqdm(range(N), desc="SBERT 图", mininterval=1.0):
        edges[i] = i                      # 防御性自环填充（正常不会触发）
        sel = [j for j in range(k + 1) if I[i, j] != i and I[i, j] >= 0][:k]
        edges[i, :len(sel)] = I[i, sel]
        weights[i, :len(sel)] = scores[i, sel]
    g = {"kind": "sbert", "k": k, "ids": list(dense.ids),
         "edges": edges, "weights": weights,
         "build_seconds": time.perf_counter() - t0,
         "mean_nbr_weight": float(weights[weights > 0].mean())}
    with open(ck, "wb") as f:
        pickle.dump(g, f)
    g["size_bytes"] = ck.stat().st_size
    return g


def load_graph(cache_dir: Path, kind: str, k: int = K_GRAPH) -> dict:
    """读旧 exp46 图缓存（迁移期间复用，避免 12min 重建）。"""
    ck = Path(cache_dir) / f"exp46_graph_{kind}_k{k}.pkl"
    with open(ck, "rb") as f:
        return pickle.load(f)


# ----------------------------------------------------------------------
# 批式 GAR（跨 query 锁步）
# ----------------------------------------------------------------------
def gar_run(seed_pools: Dict[str, List[str]], graph: dict, client,
            text_of: Callable[[str], str], qtext: Dict[str, str], c: int,
            b: int = B_BATCH, chunk_q: int = CHUNK_Q,
            tag: str = "gar") -> tuple:
    """跨 query 锁步的批式 GAR。seed_pools: {qid: [pid,...]}（R0 序）。

    打分器 = BGE reranker（client.rerank_batch，normalize=True，
    top_k=None 全打分）。逐字同 diag_exp46_gar.gar_run。

    返回 res[qid] = {r1: [(pid, score, iteration)], backfill: [pid],
    n_scored, n_graph, rounds}；stats = 计时与轮数。
    """
    ids = graph["ids"]
    edges = graph["edges"]
    pid2row = {pid: i for i, pid in enumerate(ids)}
    qids = list(seed_pools.keys())
    st = {}
    for q in qids:
        st[q] = {"initial": {pid: float(-i)
                             for i, pid in enumerate(seed_pools[q])},
                 "frontier": {}, "scores": {}, "it": 0,
                 "minscore": float("inf"), "done": False}
    rerank_ms = graph_ms = 0.0
    rounds = 0
    scored_cnt = 0
    pbar = tqdm(total=len(qids) * c, desc=tag, mininterval=2.0)
    while True:
        active = [q for q in qids if not st[q]["done"]]
        if not active:
            break
        rounds += 1
        req: Dict[str, List[str]] = {}
        for q in active:
            s = st[q]
            while True:
                if len(s["scores"]) >= c or (
                        not s["initial"] and not s["frontier"]):
                    s["done"] = True
                    break
                src = s["initial"] if s["it"] % 2 == 0 else s["frontier"]
                if not src:           # 空侧跳过换边（参考实现同）
                    s["it"] += 1
                    continue
                n = min(b, c - len(s["scores"]))
                req[q] = [pid for pid, _ in
                          sorted(src.items(), key=lambda kv: -kv[1])[:n]]
                break
        todo = [q for q in active if q in req]
        if not todo:
            continue
        t0 = time.perf_counter()
        res_batch: Dict[str, dict] = {}
        for i in range(0, len(todo), chunk_q):
            batch = todo[i:i + chunk_q]
            hits = client.rerank_batch(
                queries=[qtext[q] for q in batch],
                passages_list=[[text_of(pid) for pid in req[q]]
                               for q in batch],
                top_k=None, normalize=True)
            for q, hs in zip(batch, hits):
                res_batch[q] = {req[q][h["index"]]: float(h["score"])
                                for h in hs}
        rerank_ms += (time.perf_counter() - t0) * 1000.0
        tg = time.perf_counter()
        for q in todo:
            s = st[q]
            scored_now = sorted(res_batch[q].items(),
                                key=lambda kv: -kv[1])
            for pid, sc in scored_now:
                s["scores"][pid] = (sc, s["it"])
                s["initial"].pop(pid, None)
                s["frontier"].pop(pid, None)
            scored_cnt += len(scored_now)
            if len(s["scores"]) < c:       # 预算未尽才扩前沿（参考实现同）
                remaining = c - len(s["scores"])
                for pid, sc in scored_now:
                    if len(s["frontier"]) < remaining or sc >= s["minscore"]:
                        row = pid2row.get(pid)
                        if row is None:
                            continue
                        hit = False
                        for nb in edges[row]:
                            nb_pid = ids[int(nb)]
                            if nb_pid not in s["scores"]:
                                if (nb_pid not in s["frontier"]
                                        or sc > s["frontier"][nb_pid]):
                                    s["frontier"][nb_pid] = sc
                                    hit = True
                        if hit and sc < s["minscore"]:
                            s["minscore"] = sc
            s["it"] += 1
        graph_ms += (time.perf_counter() - tg) * 1000.0
        pbar.n = min(scored_cnt, len(qids) * c)
        pbar.refresh()
    pbar.close()
    res = {}
    for q in qids:
        s = st[q]
        r1 = sorted(s["scores"].items(),
                    key=lambda kv: (-kv[1][0], -kv[1][1]))
        r1 = [(pid, sc, it) for pid, (sc, it) in r1]
        back = []
        if len(r1) < c:                     # backfill：未尽初始页按原序
            for pid in s["initial"]:
                if len(back) >= c - len(r1):
                    break
                back.append(pid)
        res[q] = {"r1": r1, "backfill": back, "n_scored": len(r1),
                  "n_graph": sum(1 for _, _, it in r1 if it % 2 == 1),
                  "rounds": s["it"]}
    stats = {"rerank_ms": rerank_ms, "graph_ms": graph_ms,
             "rounds": rounds,
             "n_scored": sum(v["n_scored"] for v in res.values())}
    return res, stats
