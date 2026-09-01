"""评测 runner：按配置组装完整管线并跑。

step 3 验收与批次 B 七个薄脚本的公共底座：数据集资产装载
（索引/签名/语料/查询/gold/正文）、逐 seed ckpt 载入（选点规则按 ckpt
家族分派）、逐 query Round1 → TermSelector → QueryBuilder → PoolBuilder
→ BGE rerank（chunk 64 + pickle 缓存）→ 逐 query 命中向量。

报锚谱系约定（全项目统一）：
    <数据集> <ckpt族> <seed/epoch> <c_sp值> → 指标
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from tqdm import tqdm

from termrelay.data import musique, twowiki
from termrelay.data.hotpotqa import (load_passage_texts, load_val_queries,
                                     passage_text)
from termrelay.eval.metrics import all_at_k
from termrelay.index.dense import DenseIndex
from termrelay.index.signatures import TextPreprocessor
from termrelay.index.sparse import SparseRetriever
from termrelay.retrieve.candidates import HybridCandidateGenerator
from termrelay.retrieve.hybrid import Round1Builder
from termrelay.select.features import NormConstants
from termrelay.select.scorer import BridgeTermScorer
from termrelay.types import Query

# 仓库根（src/termrelay/eval/runner.py 上四级）
ROOT = Path(__file__).resolve().parents[3]
WQ = ROOT                                  # 本地布局（原 wqrag 旧目录已退役）
MODEL_PATH = WQ / "models" / "all-MiniLM-L6-v2"
SEEDS = (42, 43, 44)
QUOTA = 5                                    # 非种子额度（旧 nonseed_quota）

DATASETS: Dict[str, dict] = {
    "hotpotqa": dict(
        sparse=str(ROOT / "indexes/sparse"),
        dense=str(ROOT / "indexes/page_text_faiss"),
        page_keywords=WQ / "data/processed/keywords/page_keywords.jsonl",
        ckpt_root=WQ / "checkpoints/warmstart_prf_p77",
        metrics_dir=WQ / "logs/warmstart_prf_p77",
        epoch_rule="dev_all",                # hotpot 家族选点指标（dev All@5）
        # exp77 干净协议常数（5,998 train 标定，c_sp=2.740578）
        norm=NormConstants(c_idf=11.413, c_kb=0.8687, c_sp=2.740578),
        kind="hotpot"),
    "2wiki": dict(
        sparse=str(ROOT / "indexes/2wiki/sparse"),
        dense=str(ROOT / "indexes/2wiki/dense_page"),
        page_keywords=WQ / "data/processed/2wiki/page_keywords.jsonl",
        corpus=WQ / "data/processed/2wiki/corpus.jsonl",
        dev=WQ / "data/processed/2wiki/dev_queries.jsonl",
        ckpt_root=WQ / "checkpoints/warmstart_exp50_2wiki",
        epoch_rule="sel_all10",
        kind="2wiki"),
    "musique": dict(
        sparse=str(ROOT / "indexes/musique/sparse"),
        dense=str(ROOT / "indexes/musique/dense_page"),
        page_keywords=WQ / "data/processed/musique/page_keywords.jsonl",
        corpus=WQ / "data/processed/musique/corpus.jsonl",
        dev=WQ / "data/processed/musique/dev_queries.jsonl",
        ckpt_root=WQ / "checkpoints/warmstart_exp50_musique",
        epoch_rule="sel_all10",
        kind="musique"),
}

_HOTPOT_EPOCH_FALLBACK = {42: 5, 43: 3, 44: 2}


def pct(a: float, b: int) -> float:
    """旧 pct() 口径：a / max(b, 1) * 100.0。"""
    return a / max(b, 1) * 100.0


def _load_page_keywords(path: Path) -> dict:
    out: dict = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                e = json.loads(line)
                out[e["passage_id"]] = list(zip(e["keywords"], e["scores"]))
    return out


class EvalRunner:
    """按数据集组装评测管线。

    Parameters
    ----------
    dataset : str
        "hotpotqa" / "2wiki" / "musique"。
    device : str, optional
        缺省自动（cuda 在场用 cuda）。
    round1_k : tuple[int, int]
        Round1Builder 双路深度（默认 50/50：h50 与特征前 10 共用）。
    """

    def __init__(self, dataset: str, device: Optional[str] = None,
                 round1_k: Tuple[int, int] = (50, 50)) -> None:
        if dataset not in DATASETS:
            raise ValueError(f"未知数据集 {dataset!r}")
        self.dataset = dataset
        self.spec = DATASETS[dataset]
        self.device = device or ("cuda" if torch.cuda.is_available()
                                 else "cpu")
        self.preprocessor = TextPreprocessor()
        self.sparse = SparseRetriever.load(self.spec["sparse"])
        self.dense = DenseIndex.load(self.spec["dense"])
        self.page_keywords = _load_page_keywords(self.spec["page_keywords"])
        self._load_queries_and_texts()
        self.round1_builder = Round1Builder(
            sparse=self.sparse, dense=self.dense, sbert_model=None,
            k_dense=round1_k[0], k_sparse=round1_k[1])
        self._model = None
        self._encoded = False

    # ------------------------------------------------------------------
    # 查询 / gold / 正文（按数据集分派，口径逐字同各锚点脚本）
    # ------------------------------------------------------------------
    def _load_queries_and_texts(self) -> None:
        kind = self.spec["kind"]
        if kind == "hotpot":
            self.queries = load_val_queries(
                WQ / "checkpoints/warmstart_prf_p33/val_query_ids.json",
                WQ / "data/processed/pseudo_labels/dev_distractor_prf_v3.jsonl",
                self.preprocessor)
            self.entries = {}
            with open(WQ / "data/processed/pseudo_labels/"
                      "dev_distractor_prf_v3.jsonl", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line and "_pl_meta" not in line:
                        e = json.loads(line)
                        self.entries[e["query_id"]] = e
            texts = load_passage_texts(
                WQ / "data/raw/hotpot_dev_distractor.json")
            self.text_of = lambda pid: passage_text(texts, pid)  # noqa: E731
        else:
            if kind == "2wiki":
                self.queries = twowiki.load_dev_queries(self.spec["dev"],
                                                        self.preprocessor)
            else:
                self.queries = musique.load_dev_queries(self.spec["dev"],
                                                        self.preprocessor)
            self.entries = {}
            with open(self.spec["dev"], encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        e = json.loads(line)
                        self.entries[e["query_id"]] = e
            pid2text, self.pid2title = {}, {}
            with open(self.spec["corpus"], encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        e = json.loads(line)
                        pid2text[e["pid"]] = e["text"]
                        self.pid2title[e["pid"]] = e["title"]
            self.text_of = lambda pid: pid2text.get(pid, "")  # noqa: E731

    def gold_of(self, qid: str) -> list:
        kind = self.spec["kind"]
        if kind == "hotpot":
            return self.entries[qid]["target_passage_ids"]
        if kind == "2wiki":
            return twowiki.gold_titles(self.entries[qid], self.pid2title)
        return musique.gold_pids(self.entries[qid])

    def hit_of(self, ranked_pids: List[str], qid: str) -> Tuple[int, int]:
        """(All@10, All@5) 逐 query 命中（0/1）。"""
        kind = self.spec["kind"]
        gold = self.gold_of(qid)
        if kind == "hotpot":
            return (all_at_k(ranked_pids, gold, 10),
                    all_at_k(ranked_pids, gold, 5))
        if kind == "2wiki":
            return (twowiki.hit_at_k(ranked_pids, gold, self.pid2title, 10),
                    twowiki.hit_at_k(ranked_pids, gold, self.pid2title, 5))
        return (musique.hit_at_k(ranked_pids, gold, 10),
                musique.hit_at_k(ranked_pids, gold, 5))

    # ------------------------------------------------------------------
    # 编码器（懒加载）
    # ------------------------------------------------------------------
    def _ensure_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(str(MODEL_PATH),
                                              device=self.device)
            self.round1_builder.sbert_model = self._model
        return self._model

    def encode(self, texts: List[str], batch_size: int = 4096) -> np.ndarray:
        """L2 归一化 float32 句向量（与 SBERTEncoder.encode 等价）。"""
        model = self._ensure_model()
        return model.encode(texts, batch_size=batch_size,
                            convert_to_numpy=True, normalize_embeddings=True,
                            show_progress_bar=False).astype(np.float32)

    def encode_queries(self, batch_size: int = 128) -> None:
        """批量编码全部查询并回填 Query.emb（旧脚本 batch_size=128）。"""
        embs = self.encode([q.text for q in self.queries],
                           batch_size=batch_size)
        for i, q in enumerate(self.queries):
            q.emb = np.asarray(embs[i], dtype=np.float32)
        self._encoded = True

    # ------------------------------------------------------------------
    # ckpt 载入（选点规则按家族分派）
    # ------------------------------------------------------------------
    def epoch_of(self, seed: int) -> int:
        """hotpot 家族 = argmax dev_all；xdata 家族 = argmax sel_all10。"""
        if self.spec["epoch_rule"] == "dev_all":
            jf = self.spec["metrics_dir"] / f"metrics_s{seed}.jsonl"
            if jf.exists():
                recs = [json.loads(l) for l in
                        open(jf, encoding="utf-8") if l.strip()]
                return int(max(recs, key=lambda r: r["dev_all"])["epoch"])
            return _HOTPOT_EPOCH_FALLBACK[seed]
        mf = Path(self.spec["ckpt_root"]) / f"metrics_s{seed}.jsonl"
        recs = [json.loads(l) for l in
                mf.read_text(encoding="utf-8").splitlines() if l.strip()]
        return int(np.argmax([x["sel_all10"] for x in recs]) + 1)

    def norm_of(self) -> NormConstants:
        """hotpot = 干净常数（spec 内置）；xdata = split.json calibration。"""
        if "norm" in self.spec:
            return self.spec["norm"]
        cal = json.loads((Path(self.spec["ckpt_root"]) / "split.json")
                         .read_text(encoding="utf-8"))["calibration"]
        return NormConstants(c_idf=cal["IDF_MAX"], c_kb=cal["KB_CORPUS_MAX"],
                             c_sp=cal["SPARSE_LOG1P_DIV"])

    def load_scorer(self, seed: int, epoch: Optional[int] = None,
                    max_candidates: int = 100) -> Tuple[BridgeTermScorer, int]:
        """载入某 seed 的 BridgeTermScorer（attach 运行期依赖）。返回 (scorer, ep)。"""
        ep = epoch if epoch is not None else self.epoch_of(seed)
        norm = self.norm_of()
        scorer = BridgeTermScorer.from_checkpoint(
            str(Path(self.spec["ckpt_root"]) / f"s{seed}" / f"ep{ep}.pt"),
            legacy_norm=norm).to(self.device)
        self._ensure_model()
        cand_gen = HybridCandidateGenerator(
            dense_page_index=self.dense, sparse_retriever=self.sparse,
            page_keywords=self.page_keywords, sbert_model=self._model,
            preprocessor=self.preprocessor, top_k_dense=50, top_k_sparse=50)
        scorer.attach(candidate_builder=cand_gen, sparse=self.sparse,
                      page_keywords=self.page_keywords, encode=self.encode,
                      device=self.device, max_candidates=max_candidates)
        return scorer, ep

    # ------------------------------------------------------------------
    # 管线执行
    # ------------------------------------------------------------------
    def run_selection(self, selector, pool_builder, query_builder,
                      scorer: Optional[BridgeTermScorer] = None,
                      desc: str = "pools") -> Tuple[dict, dict]:
        """逐 query：Round1 → select → pool → qtext。

        学习选词时 selector 即 scorer（attach 过）；启发式臂用独立
        selector + 传 scorer=None。返回 (pools, qtexts)，键 = qid。
        """
        if not self._encoded:
            self.encode_queries()
        pools: Dict[str, List[str]] = {}
        qtexts: Dict[str, str] = {}
        for q in tqdm(self.queries, desc=desc, mininterval=1.0):
            r1 = self.round1_builder.build(q)
            terms = selector.select(q, r1, k=QUOTA)
            pools[q.qid] = pool_builder.build(q, r1, terms)
            qtexts[q.qid] = query_builder.build(q, terms, r1.seeds)
        return pools, qtexts

    def rerank(self, tag: str, pools: Dict[str, List[str]],
               qtexts: Dict[str, str], top_k: int = 10,
               cache_dir: Optional[Path] = None) -> Dict[str, List[str]]:
        """BGE chunk-64 批量 rerank，带 pickle 缓存（逐字同旧 rerank_tag）。"""
        from termrelay.rerank.bge_client import BGERerankerClient
        if cache_dir is None:
            cache_dir = Path(__file__).resolve().parent.parent.parent.parent \
                / "outputs" / ".cache_runner"
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        ck = cache_dir / f"{tag}_k{top_k}.pkl"
        cached = {}
        if ck.exists():
            with open(ck, "rb") as f:
                cached = pickle.load(f)
        need = [q for q in pools if q not in cached]
        if need:
            client = BGERerankerClient()
            client.health()
            for s in tqdm(range(0, len(need), 64), desc=f"rerank {tag}",
                          mininterval=1.0):
                batch = need[s:s + 64]
                res = client.rerank_batch(
                    queries=[qtexts[q] for q in batch],
                    passages_list=[[self.text_of(pid) for pid in pools[q]]
                                   for q in batch],
                    top_k=min(top_k, max(len(pools[q]) for q in batch)))
                for q, hs in zip(batch, res):
                    cached[q] = [pools[q][h["index"]] for h in hs]
            with open(ck, "wb") as f:
                pickle.dump(cached, f)
        else:
            print(f"    rerank 缓存命中: {ck.name}")
        return {q: cached[q][:top_k] for q in pools}

    def hit_arrays(self, ranked: Dict[str, List[str]],
                   qids: Optional[List[str]] = None
                   ) -> Tuple[np.ndarray, np.ndarray]:
        """逐 query (All@10, All@5) 0/1 数组（顺序 = qids / queries 文件序）。"""
        if qids is None:
            qids = [q.qid for q in self.queries]
        h10, h5 = [], []
        for qid in qids:
            a10, a5 = self.hit_of(ranked.get(qid, []), qid)
            h10.append(a10)
            h5.append(a5)
        return (np.asarray(h10, dtype=np.float64),
                np.asarray(h5, dtype=np.float64))

    def lineage(self, seed: int, epoch: int) -> str:
        """报锚谱系：<数据集> <ckpt族> <seed/epoch> <c_sp值>。"""
        norm = self.norm_of()
        return (f"{self.dataset} {Path(self.spec['ckpt_root']).name} "
                f"s{seed}/ep{epoch} c_sp={norm.c_sp:.6g}")
