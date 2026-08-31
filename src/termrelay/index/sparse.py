"""Sparse hit counting retrieval based on keyword inverted index.

Score computation:
    score(p) = Σ_{k ∈ query_kws ∩ page_kws} idf(k) × keybert_score(k, p)

矩阵 M[p, k] = idf(k) · kb(p, k)。

Implementation uses scipy CSR matrix for O(|V|) memory and O(non-zero)
computation speed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.sparse import csr_matrix, save_npz, load_npz


@dataclass
class RetrievalResult:
    """A single retrieval result.

    Parameters
    ----------
    passage_id : str
        Unique passage identifier.
    score : float
        Retrieval score (higher = more relevant).
    rank : int
        0-based rank in the result list.
    """

    passage_id: str
    score: float
    rank: int


class SparseRetriever:
    """Keyword-based sparse retrieval with IDF × KeyBERT weighting.

    Parameters
    ----------
    matrix : csr_matrix
        Sparse matrix [N_pages × |V|], M[p, k] = idf(k) × keybert_score(k, p).
    passage_ids : list[str]
        Row index → passage_id mapping.
    keyword_to_id : dict[str, int]
        Keyword string → column index mapping.
    """

    def __init__(
        self,
        matrix: csr_matrix,
        passage_ids: List[str],
        keyword_to_id: Dict[str, int],
    ) -> None:
        # float32: ranking precision is ample (idf×keybert values), halves
        # memory, and keeps matmul chains in float32 (query vectors already
        # were — float64 M silently promoted them before).
        self.matrix = matrix.astype(np.float32, copy=False)
        self.passage_ids = passage_ids
        self.keyword_to_id = keyword_to_id
        self._passage_id_to_idx = {pid: i for i, pid in enumerate(passage_ids)}

    @classmethod
    def build(
        cls,
        page_keywords: Dict[str, List[Tuple[str, float]]],
        vocabulary: Dict[str, int],
    ) -> "SparseRetriever":
        """Build sparse retriever from per-page keywords and vocabulary.

        Parameters
        ----------
        page_keywords : dict
            ``passage_id → [(keyword, keybert_score), ...]``.
        vocabulary : dict
            ``keyword → id`` from the global vocabulary.

        Returns
        -------
        SparseRetriever
            Built retriever instance.
        """
        passage_ids = list(page_keywords.keys())
        N = len(passage_ids)
        V = len(vocabulary)

        # 1. Compute df(k): how many pages each keyword appears in
        df = np.zeros(V, dtype=np.int64)
        for pid, kws in page_keywords.items():
            seen: set[str] = set()
            for kw, _ in kws:
                if kw in vocabulary and kw not in seen:
                    df[vocabulary[kw]] += 1
                    seen.add(kw)

        # 2. Smoothed IDF: log((N+1)/(df+1)) + 1
        idf = np.log((N + 1) / (df + 1)) + 1.0

        # 3. Build sparse matrix (COO format first, then convert to CSR)
        rows: List[int] = []
        cols: List[int] = []
        values: List[float] = []
        for p_idx, pid in enumerate(passage_ids):
            for kw, kb_score in page_keywords[pid]:
                if kw not in vocabulary:
                    continue
                k_idx = vocabulary[kw]
                rows.append(p_idx)
                cols.append(k_idx)
                values.append(float(idf[k_idx] * kb_score))

        matrix = csr_matrix(
            (values, (rows, cols)),
            shape=(N, V),
            dtype=np.float32,
        )

        return cls(matrix, passage_ids, vocabulary)

    def retrieve(
        self,
        query_keywords: List[str],
        top_k: int = 100,
    ) -> List[RetrievalResult]:
        """Retrieve top-k passages given query keywords.

        Parameters
        ----------
        query_keywords : list[str]
            Query-side keyword list (deduplicated).
        top_k : int
            Number of results to return.

        Returns
        -------
        list[RetrievalResult]
            Ranked passage results.
        """
        query_vec = np.zeros(self.matrix.shape[1], dtype=np.float32)
        hits = 0
        for kw in set(query_keywords):
            if kw in self.keyword_to_id:
                query_vec[self.keyword_to_id[kw]] = 1.0
                hits += 1

        if hits == 0:
            return []

        # scores[p] = matrix[p] @ query_vec
        scores = self.matrix @ query_vec  # shape: (N,)

        # Top-k
        if top_k >= len(scores):
            top_indices = np.argsort(scores)[::-1]
        else:
            top_indices = np.argpartition(scores, -top_k)[-top_k:]
            top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

        results: List[RetrievalResult] = []
        for rank, p_idx in enumerate(top_indices):
            if scores[p_idx] <= 0:
                break  # stop at zero scores
            results.append(RetrievalResult(
                passage_id=self.passage_ids[p_idx],
                score=float(scores[p_idx]),
                rank=rank,
            ))
        return results

    def compute_rank(
        self,
        target_passage_id: str,
        query_keywords: List[str],
    ) -> int:
        """Compute the rank of a target passage given query keywords.

        Rank starts from 1. If the target passage is not in the pool,
        returns len(pool) + 1.

        Parameters
        ----------
        target_passage_id : str
            The passage whose rank we want.
        query_keywords : list[str]
            Query-side keyword list.

        Returns
        -------
        int
            1-based rank of the target passage.
        """
        if target_passage_id not in self._passage_id_to_idx:
            return len(self.passage_ids) + 1

        query_vec = np.zeros(self.matrix.shape[1], dtype=np.float32)
        for kw in set(query_keywords):
            if kw in self.keyword_to_id:
                query_vec[self.keyword_to_id[kw]] = 1.0

        scores = self.matrix @ query_vec
        target_idx = self._passage_id_to_idx[target_passage_id]
        target_score = scores[target_idx]

        # Rank = number of passages with strictly higher score + 1
        rank = int(np.sum(scores > target_score)) + 1
        return rank

    def save(self, dir_path: str | Path) -> None:
        """Save sparse retriever to disk.

        Parameters
        ----------
        dir_path : str or Path
            Directory to save files in.
        """
        dir_path = Path(dir_path)
        dir_path.mkdir(parents=True, exist_ok=True)
        save_npz(dir_path / "sparse_matrix.npz", self.matrix)
        with open(dir_path / "passage_ids.json", "w", encoding="utf-8") as f:
            json.dump(self.passage_ids, f)
        with open(dir_path / "keyword_to_id.json", "w", encoding="utf-8") as f:
            json.dump(self.keyword_to_id, f, ensure_ascii=False)

    @classmethod
    def load(cls, dir_path: str | Path) -> "SparseRetriever":
        """Load sparse retriever from disk.

        Parameters
        ----------
        dir_path : str or Path
            Directory containing saved files.

        Returns
        -------
        SparseRetriever
            Loaded retriever instance.
        """
        dir_path = Path(dir_path)
        matrix = load_npz(dir_path / "sparse_matrix.npz")
        with open(dir_path / "passage_ids.json", "r", encoding="utf-8") as f:
            passage_ids = json.load(f)
        with open(dir_path / "keyword_to_id.json", "r", encoding="utf-8") as f:
            keyword_to_id = json.load(f)
        return cls(matrix, passage_ids, keyword_to_id)
