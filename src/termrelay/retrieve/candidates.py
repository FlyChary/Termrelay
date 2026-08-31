"""候选词生成：双路（Dense + Sparse）页面召回 → 签名并集 → ω(p)·kb 排序。

逐字迁自 wqrag/retrieval/candidate.py 的 HybridCandidateGenerator
（PageBasedCandidateGenerator 不在锚点链路上，不迁）。

Dense 路：query → dense 检索 → top-K1 页 → 签名。
Sparse 路：query 词元 lemma → sparse 检索 → top-K2 页 → 签名。
两路页面按排名权重 ω(p) = Σ 1/(rank+1) 合并（双路命中累加），
词分 = max(ω(p) × kb(p,k))，降序 → top-M 候选。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, List, Tuple

from tqdm import tqdm

if TYPE_CHECKING:
    from termrelay.index.dense import DenseIndex
    from termrelay.index.sparse import SparseRetriever


class HybridCandidateGenerator:
    """双路（Dense + Sparse）候选词生成器。

    语义匹配（Dense）与词面匹配（Sparse）互补：单一通道的失效模式
    可被另一通道覆盖。

    Parameters
    ----------
    dense_page_index : DenseIndex
        段落全文 FAISS 索引。
    sparse_retriever : SparseRetriever
        签名倒排检索器。
    page_keywords : dict
        ``passage_id → [(keyword, keybert_score), ...]``。
    sbert_model : SentenceTransformer
        查询编码用 SBERT 模型。
    preprocessor : TextPreprocessor
        分词器（取 lemma 走 sparse 路）。
    top_k_dense : int
        Dense 路页面深度（锚点配置 = 50）。
    top_k_sparse : int
        Sparse 路页面深度（锚点配置 = 50）。
    """

    def __init__(
        self,
        dense_page_index: "DenseIndex",
        sparse_retriever: "SparseRetriever",
        page_keywords: Dict[str, List[Tuple[str, float]]],
        sbert_model,
        preprocessor,
        top_k_dense: int = 50,
        top_k_sparse: int = 50,
    ) -> None:
        self.dense_index = dense_page_index
        self.sparse_retriever = sparse_retriever
        self.page_keywords = page_keywords
        self.sbert = sbert_model
        self.preprocessor = preprocessor
        self.top_k_dense = top_k_dense
        self.top_k_sparse = top_k_sparse

    def generate(
        self, query_text: str
    ) -> Tuple[List[str], Dict[str, float]]:
        """单查询候选词生成。

        ``generate_batch``（训练路径）的单查询镜像：dense top-K1 页 +
        sparse(query 词元 lemma) top-K2 页，按排名权重合并（双路命中
        累加权重），词分 = max(页权重 × keybert 分)，降序。

        Returns
        -------
        candidates : list[str]
            去重候选词，按分数降序。
        keyword_scores : dict[str, float]
            词 → 分数。
        """
        # Dense 路
        dense_results = self.dense_index.query(
            query_text, self.sbert, top_k=self.top_k_dense
        )[0]  # [(pid, score), ...]

        # Sparse 路（query 词元 → sparse 检索）
        tokens = self.preprocessor.tokenize(query_text)
        query_kws = [t.lemma for t in tokens]
        sparse_results = self.sparse_retriever.retrieve(
            query_kws, top_k=self.top_k_sparse
        )

        # 排名权重合并（双路互相加强）
        page_scores: Dict[str, float] = {}
        for rank, (pid, _) in enumerate(dense_results):
            page_scores[pid] = page_scores.get(pid, 0) + 1.0 / (rank + 1)
        for rank, r in enumerate(sparse_results):
            page_scores[r.passage_id] = page_scores.get(r.passage_id, 0) + 1.0 / (rank + 1)

        # 合并页 → 词分
        keyword_scores: Dict[str, float] = {}
        for pid, page_weight in page_scores.items():
            for kw, kb_score in self.page_keywords.get(pid, []):
                combined = page_weight * kb_score
                if kw not in keyword_scores or keyword_scores[kw] < combined:
                    keyword_scores[kw] = combined

        candidates = sorted(
            keyword_scores.keys(),
            key=lambda k: keyword_scores[k],
            reverse=True,
        )
        return candidates, keyword_scores

    def generate_batch(
        self, query_texts: List[str]
    ) -> List[Tuple[List[str], Dict[str, float]]]:
        """批量生成：dense 批量查询 + 逐查询 sparse。"""
        # Dense 批量查询
        dense_batch = self.dense_index.query(
            query_texts, self.sbert, top_k=self.top_k_dense
        )

        # Sparse：逐查询分词
        tokenized = [
            self.preprocessor.tokenize(t) for t in tqdm(
                query_texts,
                total=len(query_texts),
                desc="Tokenizing",
                mininterval=0.5,
            )
        ]
        sparse_batch = []
        for tokens in tqdm(
            tokenized,
            total=len(tokenized),
            desc="Sparse retrieval",
            mininterval=0.5,
        ):
            query_kws = [t.lemma for t in tokens]
            sparse_results = self.sparse_retriever.retrieve(
                query_kws, top_k=self.top_k_sparse
            )
            sparse_batch.append(
                [(r.passage_id, r.score) for r in sparse_results]
            )

        results: List[Tuple[List[str], Dict[str, float]]] = []
        for dense_results, sparse_pages in tqdm(
            zip(dense_batch, sparse_batch),
            total=len(dense_batch),
            desc="Merging candidates",
            mininterval=0.5,
        ):
            page_scores: Dict[str, float] = {}
            for rank, (pid, _) in enumerate(dense_results):
                page_scores[pid] = page_scores.get(pid, 0) + 1.0 / (rank + 1)
            for rank, (pid, _) in enumerate(sparse_pages):
                page_scores[pid] = page_scores.get(pid, 0) + 1.0 / (rank + 1)

            keyword_scores: Dict[str, float] = {}
            for pid, page_weight in page_scores.items():
                for kw, kb_score in self.page_keywords.get(pid, []):
                    combined = page_weight * kb_score
                    if kw not in keyword_scores or keyword_scores[kw] < combined:
                        keyword_scores[kw] = combined

            candidates = sorted(
                keyword_scores.keys(),
                key=lambda k: keyword_scores[k],
                reverse=True,
            )
            results.append((candidates, keyword_scores))
        return results
