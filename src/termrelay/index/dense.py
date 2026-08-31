"""Dense retrieval based on SBERT encoding + FAISS index.

MiniLM 384 维句向量 + FAISS IndexFlatIP（L2 归一化后内积 = 余弦）。

Supports two encode modes:
- 'text': encode passage full text
- 'keyword': encode concatenated top-30 keyword string
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple, Union

import faiss
import numpy as np
from tqdm import tqdm as _tqdm


class DenseIndex:
    """FAISS index wrapper for SBERT-based dense retrieval.

    Uses IndexFlatIP (inner product) with normalized embeddings,
    which is mathematically equivalent to cosine similarity.

    Parameters
    ----------
    faiss_index : faiss.Index
        The FAISS index instance.
    ids : list[str]
        ID for each vector in the index.
    embedding_dim : int
        Embedding dimension.
    """

    def __init__(
        self,
        faiss_index,
        ids: List[str],
        embedding_dim: int,
    ) -> None:
        self.faiss_index = faiss_index
        self.ids = ids
        self.embedding_dim = embedding_dim
        self._id_to_idx = {id_: i for i, id_ in enumerate(ids)}

    @classmethod
    def build(
        cls,
        texts: List[str],
        ids: List[str],
        sbert_model,
        batch_size: int = 64,
        normalize: bool = True,
    ) -> "DenseIndex":
        """Build a FAISS index from a list of texts.

        Parameters
        ----------
        texts : list[str]
            Texts to encode.
        ids : list[str]
            Corresponding IDs (same length as texts).
        sbert_model : SentenceTransformer
            SBERT model for encoding.
        batch_size : int
            Encoding batch size.
        normalize : bool
            Whether to L2-normalize embeddings (required for IP = cosine).

        Returns
        -------
        DenseIndex
            Built index instance.
        """
        assert len(texts) == len(ids), f"{len(texts)} texts vs {len(ids)} ids"

        embeddings = sbert_model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=normalize,
            show_progress_bar=False,
        ).astype(np.float32)

        dim = embeddings.shape[1]

        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)

        return cls(index, list(ids), dim)

    def query(
        self,
        query_text: Union[str, List[str]],
        sbert_model,
        top_k: int = 100,
        normalize: bool = True,
        show_progress_bar: bool = False,
    ) -> List[List[Tuple[str, float]]]:
        """Query the index for top-k nearest neighbors.

        Parameters
        ----------
        query_text : str or list[str]
            Single query string or list of query strings.
        sbert_model : SentenceTransformer
            SBERT model for encoding queries.
        top_k : int
            Number of nearest neighbors to return.
        normalize : bool
            Whether to L2-normalize query embeddings.
        show_progress_bar : bool
            Show a tqdm progress bar during SBERT encoding (default False).

        Returns
        -------
        list[list[tuple[str, float]]]
            Outer list = batch dimension, inner list = [(id, score), ...]
            sorted by score descending.
        """
        if isinstance(query_text, str):
            queries = [query_text]
        else:
            queries = query_text

        query_embs = sbert_model.encode(
            queries,
            batch_size=32,
            convert_to_numpy=True,
            normalize_embeddings=normalize,
            show_progress_bar=show_progress_bar,
        ).astype(np.float32)

        scores, indices = self.faiss_index.search(query_embs, top_k)

        results: List[List[Tuple[str, float]]] = []
        for i in _tqdm(range(len(queries)), total=len(queries), leave=False, desc="Results", disable=True):
            r = [
                (self.ids[indices[i, j]], float(scores[i, j]))
                for j in range(top_k)
                if indices[i, j] >= 0
            ]
            results.append(r)
        return results

    def save(self, dir_path: str | Path) -> None:
        """Save index to disk.

        Parameters
        ----------
        dir_path : str or Path
            Directory to save files in.
        """
        dir_path = Path(dir_path)
        dir_path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.faiss_index, str(dir_path / "index.faiss"))
        with open(dir_path / "ids.json", "w", encoding="utf-8") as f:
            json.dump(self.ids, f, ensure_ascii=False)
        with open(dir_path / "meta.json", "w", encoding="utf-8") as f:
            json.dump({"embedding_dim": self.embedding_dim}, f)

    @classmethod
    def load(cls, dir_path: str | Path) -> "DenseIndex":
        """Load index from disk.

        Parameters
        ----------
        dir_path : str or Path
            Directory containing index files.

        Returns
        -------
        DenseIndex
            Loaded index instance.
        """
        dir_path = Path(dir_path)
        index = faiss.read_index(str(dir_path / "index.faiss"))
        with open(dir_path / "ids.json", "r", encoding="utf-8") as f:
            ids = json.load(f)
        with open(dir_path / "meta.json", "r", encoding="utf-8") as f:
            meta = json.load(f)
        return cls(index, ids, meta["embedding_dim"])
