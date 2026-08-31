"""CEQE-MaxPool 选词器：Contextualized Embeddings for Query Expansion。

逐字迁自 wqrag/scripts/diag_exp80_ceqe_selector.py（exp80 验证：
审计 A 逐条对照 + 审计 B ov20=19/ρ=0.98 + 100 条 sanity 通过；
验收锚 = reports/exp80_step1_sample100.jsonl）。

方法出处 = CEQE（Datta, Gauch & Moscatiello, ECIR 2021）的 max-pool
变体，按官方 release 数学复现（不封装官方脚本——其 transformers 2.x
API 在 torch 2.5 下不可用）。与 select/heuristics.py 的消融臂地位
不同：有文献出处的对照方法，独立成文件。

官方数学（复现要点，行号指 ceqe-release）：
- 层 = BERT hidden_states 按官方索引算术 hs[:-1][-2]
  （2.3.0 结构 emb+12 层 = 13 个；去末位后 [−2] = 第 10 层输出）
- 嵌入 = per-token × input_mask，第一个全零行截断（graph.py:48-86）
- 词片拼接 = ## 拼回前一词，词内 token 向量 **mean**-pool
  （tokens_to_terms.py:4-56；first 变体 ρ 0.975，官方口径取 mean）
- 相似度 = 1 − cosine = 单位化点积（get_similarity.py:61-78）
- 归一化 = (q_t, d) 全部 mention 相似度之和（含文档侧 [CLS]/[SEP]）
- max-pool = 对 query 词取 max，排除 query 侧 [CLS]/[SEP]
- mention 聚合 = **sum**（审计 B 证实 max 变体 ρ 从 0.98 掉到 0.84）
- 分块 = max_seq_len−2 窗口 + 词片边界回退（现行官方源码口径；
  固定窗口版差异可忽略但非当前源码）

协议适配（exp80 定案）：
- 文档先验 = ω(p) = Σ_paths 1/(1+rank) 归一为概率分布（正缩放，
  不影响 top-5 顺序），**不用**官方 softmax(检索分)（dense/sparse
  量纲不可比），**不引入** RRF k=60 常数。
- 反馈 R = dense-10 ∪ sparse-lemma-10 并集（论文口径，同 RM3）。
- 最终选择 = 候选表 V\\S ∩ CEQE 分 top-5，(−score, 词形)裁决。
  官方 get_unique_expansion_terms（krovetz + rmstop + [CLS]/[SEP]）
  **整体被 V\\S 取代**，只保留按分降序——那套过滤没有迁过来。
- query = 完整问句，不去停用词。

缓存：反馈页的 (terms, mean-pooled 嵌入) 按
config = (model, layer, max_seq_len, dtype) 缓存（不匹配自动重建）；
否则 2Wiki 会重复编码大量页面。默认 fp16 存储（主实验口径）。
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Dict, List, Tuple

import numpy as np
import torch

from termrelay.types import Query, Round1

if TYPE_CHECKING:
    from termrelay.retrieve.candidates import HybridCandidateGenerator

MAX_SEQ_LEN = 128
SPECIAL = {"[CLS]", "[SEP]"}
DEFAULT_CACHE = Path(__file__).resolve().parent.parent.parent.parent \
    / "outputs" / ".cache" / "ceqe_page_terms.pkl"


def pick_layer(hidden_states, mode: str):
    """层选择。official = 官方索引算术 hs[:-1][-2]（2.3.0 结构下 =
    第 10 层输出）；L11/L12 = 字面倒数第二/第一层（审计排查用：
    L11 ρ 0.972、L12 ρ 0.967，都比 official 差）。"""
    if mode == "official":
        return hidden_states[:-1][-2]
    if mode == "L11":
        return hidden_states[-2]
    if mode == "L12":
        return hidden_states[-1]
    raise ValueError(f"unknown layer mode: {mode}")


class CEQEEncoder:
    """BERT 编码器 + 官方分块/嵌入复现（逐字迁自 exp80 脚本）。"""

    def __init__(self, model_name: str, layer_mode: str, device: str,
                 max_seq_len: int = MAX_SEQ_LEN, batch_size: int = 48):
        from transformers import BertModel, BertTokenizer
        self.tok = BertTokenizer.from_pretrained(model_name)
        self.model = BertModel.from_pretrained(model_name).to(device).eval()
        self.layer_mode = layer_mode
        self.max_seq_len = max_seq_len
        self.batch_size = batch_size
        self.device = device

    def chunk_tokens(self, text: str) -> List[List[str]]:
        """官方文档分块（extract_features.py:158-171）：max_seq_len−2
        窗口，窗口尾在 ## 词片上则回退到词片边界。"""
        tokens_a = self.tok.tokenize(text)
        m = self.max_seq_len - 2
        chunks, begin = [], 0
        while begin < len(tokens_a):
            end = begin + m
            if end < len(tokens_a):
                while tokens_a[end].startswith("##"):
                    end -= 1
            chunks.append(tokens_a[begin:end])
            begin = end
        if not chunks:
            chunks = [[]]
        return chunks

    def build_features(self, chunks_tokens):
        """[CLS]+chunk+[SEP]，pad 到 max_seq_len；segment 实位 1、
        padding 0（extract_features.get_input_features:95-117）。"""
        input_ids, masks, segs, tokens_list = [], [], [], []
        L = self.max_seq_len
        for toks in chunks_tokens:
            toks = toks[:L - 2]
            tokens = ["[CLS]"] + toks + ["[SEP]"]
            ids = self.tok.convert_tokens_to_ids(tokens)
            pad = L - len(ids)
            input_ids.append(ids + [0] * pad)
            masks.append([1] * len(ids) + [0] * pad)
            segs.append([1] * len(ids) + [0] * pad)
            tokens_list.append(tokens)
        return (torch.tensor(input_ids, dtype=torch.long),
                torch.tensor(masks, dtype=torch.long),
                torch.tensor(segs, dtype=torch.long), tokens_list)

    @torch.no_grad()
    def encode_chunks(self, chunks_tokens):
        """逐 chunk 返回 (tokens, per-token 嵌入 [NONE pooling × mask，
        第一个全零行截断])——graph.get_embedding_matrix +
        remove_zero_tokens 的复现。"""
        ids, masks, segs, tokens_list = self.build_features(chunks_tokens)
        outs = []
        for s in range(0, len(ids), self.batch_size):
            e = min(s + self.batch_size, len(ids))
            out = self.model(input_ids=ids[s:e].to(self.device),
                             attention_mask=masks[s:e].to(self.device),
                             token_type_ids=segs[s:e].to(self.device),
                             output_hidden_states=True)
            layer = pick_layer(out.hidden_states, self.layer_mode)
            masked = layer * masks[s:e].unsqueeze(-1).float().to(self.device)
            outs.append(masked.cpu().numpy())
        emb_all = np.concatenate(outs, axis=0).astype(np.float32)
        results = []
        zeros = np.zeros(emb_all.shape[2], dtype=np.float32)
        for i in range(emb_all.shape[0]):
            rows = []
            for k in emb_all[i]:
                if np.array_equal(k, zeros):
                    break
                rows.append(k)
            results.append((tokens_list[i],
                            np.asarray(rows, dtype=np.float32)))
        return results


def tokens_to_terms(tokens, embeds):
    """官方词片拼词（main/tokens_to_terms.get_terms:4-44）逐字复现。"""
    terms, term_embeds = [], []
    for j, token in enumerate(tokens):
        te = np.asarray(embeds[j]).reshape(1, -1)
        if token.startswith("##"):
            prev = terms.pop()
            if prev == "[CLS]":
                terms.append("[CLS]")
                terms.append(token)
                term_embeds.append(te)
                continue
            terms.append(prev + token[2:])
            prev_e = term_embeds.pop()
            term_embeds.append(np.append(prev_e, te, axis=0))
        else:
            terms.append(token)
            term_embeds.append(te)
    return terms, term_embeds


def pool_terms(terms, term_embeds):
    """词内 token 向量 mean-pool（get_terms_embeds_pooled:47-56）。"""
    vecs = np.asarray([np.mean(e, axis=0) for e in term_embeds],
                      dtype=np.float32) if term_embeds else \
        np.zeros((0, 768), dtype=np.float32)
    return terms, vecs


def ceqe_maxpool_scores(query_terms, query_vecs, docs, doc_weights):
    """官方 max-pool 打分数学（逐字迁自 exp80 脚本）。

    query_terms/query_vecs: query 词序列（含 [CLS]/[SEP]，聚合时排除）
    docs: list[(doc_id, term_names(mention 级，含 [CLS]/[SEP]), term_vecs)]
    doc_weights: dict doc_id → 权重（exp80 协议 = 归一化 ω）
    返回 dict term → Σ_d maxpool(d,t)·w(d)。

    官方语义复现要点（get_similarity_queryTerms_and_docsTerms_CAR:61-78
    + queryTerm_vs_per_doc_context_rm.py:60-102）：
      - similarity_q 按 **query 词名**分桶：同名 query 词多次出现
        （不同上下文向量）时，各次 mention 并入同一池后一起归一化；
      - 归一化分母 = 该 (query词名, 文档) 池内全部 mention 相似度之和
        （含文档侧 [CLS]/[SEP] mention）；
      - mention 聚合 = sum（官方；max 变体 ρ 掉到 0.84）；
      - max-pool 对 query 词名取 max。"""
    q_keep = [j for j, t in enumerate(query_terms) if t not in SPECIAL]
    if not q_keep:
        return {}
    Q = query_vecs[q_keep]
    Q = Q / np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-12)
    # query 词按名分桶（保持首现序；同名多出现的行并入同一池）
    qnames: List[str] = []
    qname_rows: Dict[str, list] = {}
    for r, j in enumerate(q_keep):
        nm = query_terms[j]
        if nm not in qname_rows:
            qname_rows[nm] = []
            qnames.append(nm)
        qname_rows[nm].append(r)
    exp_scores: Dict[str, float] = {}
    for doc_id, names, D in docs:
        if D.shape[0] == 0:
            continue
        Dn = D / np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1e-12)
        sims = Q @ Dn.T                                  # (n_qrow, n_mention)
        uniq = list(dict.fromkeys(names))
        idx = {nm: i for i, nm in enumerate(uniq)}
        name_idx = np.array([idx[nm] for nm in names], dtype=np.int64)
        mat = np.zeros((len(qnames), len(uniq)), dtype=np.float64)
        any_valid = False
        for qi, nm_q in enumerate(qnames):
            rows = qname_rows[nm_q]
            pool = sims[rows, :].astype(np.float64)
            norm = float(pool.sum())
            if norm == 0.0:
                continue
            sums = np.zeros(len(uniq), dtype=np.float64)
            np.add.at(sums, np.tile(name_idx, len(rows)), pool.ravel())
            mat[qi] = sums / norm
            any_valid = True
        if not any_valid:
            continue
        final = mat.max(axis=0)
        w = float(doc_weights.get(doc_id, 0.0))
        for i, nm in enumerate(uniq):
            exp_scores[nm] = exp_scores.get(nm, 0.0) + float(final[i]) * w
    return exp_scores


def _dedup(pids: List[str]) -> List[str]:
    """去重保序（旧脚本 dedup 逐字）。"""
    out, seen = [], set()
    for x in pids:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


class CEQESelector:
    """CEQE-MaxPool 选词，实现 TermSelector 协议。

    Parameters
    ----------
    candidate_builder : HybridCandidateGenerator
        候选词表（与 RM3 / BridgeTermScorer 同一候选表）。
    text_of : callable
        pid → 页面正文（与签名抽取、rerank 同源）。
    model_path : str
        BERT 本地目录或 HF repo id（bert-base-uncased）。
    device : str
        BERT 前向设备（同一设备同一批前向确定性）。
    layer_mode : str
        "official"（默认；倒数第二层按官方索引算术）/ "L11" / "L12"。
    max_candidates : int
        候选词截断 M（= 100）。
    k_fb : int
        反馈 R 每路深度（= 10）。
    cache_path : Path | str
        反馈页 (terms, 嵌入) 缓存文件。
    cache_fp32 : bool
        缓存精度（默认 fp16 = exp80 主实验口径）。
    cache_model_tag : str, optional
        缓存 config 键里的模型名（默认 = model_path）。复用旧仓库
        缓存时传其原始键 "models/bert-base-uncased"。
    """

    def __init__(self, candidate_builder: "HybridCandidateGenerator",
                 text_of: Callable[[str], str], model_path: str,
                 device: str, layer_mode: str = "official",
                 max_candidates: int = 100, k_fb: int = 10,
                 cache_path=DEFAULT_CACHE, cache_fp32: bool = False,
                 cache_model_tag: str | None = None) -> None:
        self.candidate_builder = candidate_builder
        self.text_of = text_of
        self.max_candidates = max_candidates
        self.k_fb = k_fb
        self.encoder = CEQEEncoder(model_path, layer_mode, device)
        self.cache_path = Path(cache_path)
        self.cache_fp32 = cache_fp32
        self._dtype_tag = "fp32" if cache_fp32 else "fp16"
        self._cache_cfg = (cache_model_tag if cache_model_tag is not None
                           else model_path, layer_mode,
                           self.encoder.max_seq_len, self._dtype_tag)
        self._cache: Dict[str, Tuple[tuple, np.ndarray]] = {}
        self._load_cache()

    def _load_cache(self) -> None:
        if not self.cache_path.exists():
            return
        try:
            with open(self.cache_path, "rb") as f:
                loaded = pickle.load(f)
            if loaded.get("config") == self._cache_cfg:
                self._cache = loaded["pages"]
            # config 不匹配 → 空缓存，首次编码后自动重建（旧行为逐字）
        except Exception:
            self._cache = {}

    def _save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.cache_path, "wb") as f:
            pickle.dump({"config": self._cache_cfg, "pages": self._cache}, f)

    def warm_pids(self, pids: List[str]) -> None:
        """批量预热：全局去重后一次编码缺失页（旧脚本口径）。"""
        self._ensure_pages(_dedup(list(pids)))

    def _ensure_pages(self, r_pages: List[str]) -> None:
        """缺失页 → 官方分块 + BERT 编码 + 词片拼接 + mean-pool → 缓存。"""
        missing = sorted(pid for pid in r_pages if pid not in self._cache)
        if not missing:
            return
        chunk_ids, chunk_toks = [], []
        for pid in missing:
            for ch in self.encoder.chunk_tokens(self.text_of(pid)):
                chunk_ids.append(pid)
                chunk_toks.append(ch)
        chunk_res = self.encoder.encode_chunks(chunk_toks)
        by_doc: Dict[str, list] = {}
        for pid, (toks, emb) in zip(chunk_ids, chunk_res):
            by_doc.setdefault(pid, []).append((toks, emb))
        store_dtype = np.float32 if self.cache_fp32 else np.float16
        for pid in missing:
            names_all, vecs_all = [], []
            for toks, emb in by_doc.get(pid, []):
                names, t_emb = tokens_to_terms(toks, emb)
                _, vecs = pool_terms(names, t_emb)
                names_all.extend(names)
                if vecs.shape[0]:
                    vecs_all.append(vecs)
            D = (np.concatenate(vecs_all, 0) if vecs_all else
                 np.zeros((0, 768), dtype=np.float32))
            self._cache[pid] = (tuple(names_all), D.astype(store_dtype))
        self._save_cache()

    def _doc_repr(self, pid: str):
        names, D = self._cache[pid]
        return list(names), np.asarray(D, dtype=np.float32)

    # ------------------------------------------------------------------
    # TermSelector 协议
    # ------------------------------------------------------------------
    def select(self, query: Query, round1: Round1, k: int = 5) -> List[str]:
        """非种子词、分数降序、长度恰 k（可行候选不足则更短）。

        逐字同旧 ceqe_select：
        - ω → 归一概率分布（正缩放不改 top-5 顺序）；
        - R = dedup(dense[:10] 序 + sparse-lemma[:10] 序)，文档按此序
          进入打分（浮点累加顺序不可改）；
        - query = 完整问句（截断 max_seq_len−2）；
        - 可行集 = 候选表 \\ seeds ∩ V；top-k 按 (−分, 词形)。
        每次调用独立重编码 query（无内部 query 缓存）→ 双跑确定性可验。
        """
        d10 = round1.dense_scores[:self.k_fb]
        s10 = round1.sparse_scores[:self.k_fb]
        omega: Dict[str, float] = {}
        for route in (d10, s10):
            for r0, (pid, _sc) in enumerate(route):
                omega[pid] = omega.get(pid, 0.0) + 1.0 / (r0 + 1)
        z = sum(omega.values())
        doc_w = {pid: w / z for pid, w in omega.items()}

        r_pages = _dedup([pid for pid, _ in d10] + [pid for pid, _ in s10])
        self._ensure_pages(r_pages)
        q_ch = [self.encoder.tok.tokenize(query.text)
                [:self.encoder.max_seq_len - 2]]
        q_toks, q_emb = self.encoder.encode_chunks(q_ch)[0]
        q_terms, q_vecs = pool_terms(*tokens_to_terms(q_toks, q_emb))
        docs = [(pid, *self._doc_repr(pid)) for pid in r_pages]
        scores = ceqe_maxpool_scores(q_terms, q_vecs, docs, doc_w)

        cands, _ = self.candidate_builder.generate(query.text)
        cands = cands[:self.max_candidates]
        cands_adm = [w for w in cands
                     if w not in round1.seeds and w in round1.vocab]
        return sorted(cands_adm,
                      key=lambda w: (-scores.get(w, 0.0), w))[:k]
