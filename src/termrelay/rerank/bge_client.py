"""BGE reranker HTTP client for TermRelay.

Talks to the FastAPI service running in WSL (see ~/services/bge_rerank/server.py).
Uses trust_env=False to bypass any Clash / v2ray system proxy that would otherwise
try to route localhost traffic through 127.0.0.1:7890.
"""
from __future__ import annotations

from typing import Optional

import requests


class BGERerankerClient:
    """Thin HTTP wrapper around the BGE reranker service."""

    def __init__(
        self,
        base_url: str = 'http://127.0.0.1:8765',
        timeout: float = 60.0,
        trust_env: bool = False,
    ):
        """
        Args:
            base_url: Service address. Use 127.0.0.1 (not localhost) to avoid IPv6
                and DNS quirks on Windows.
            timeout: Per-request timeout in seconds.
            trust_env: If False (default), ignore http_proxy / https_proxy env vars.
                This is important because system-level proxies (Clash, v2ray) will
                often try to route even localhost through the proxy port, causing
                20+ second delays before falling back.
        """
        self.base_url = base_url.rstrip('/')
        self.timeout = timeout
        self.sess = requests.Session()
        self.sess.trust_env = trust_env

    # ------------------------------------------------------------------
    # health
    # ------------------------------------------------------------------
    def health(self) -> dict:
        r = self.sess.get(f'{self.base_url}/health', timeout=5)
        r.raise_for_status()
        return r.json()

    # ------------------------------------------------------------------
    # single-query rerank
    # ------------------------------------------------------------------
    def rerank(
        self,
        query: str,
        passages: list[str],
        top_k: Optional[int] = None,
        normalize: bool = True,
        return_scores_only: bool = False,
    ) -> list[dict]:
        """Rerank passages for a single query.

        Args:
            query: The query string.
            passages: Candidate passages to score.
            top_k: If set, only return top-K hits.
            normalize: Apply sigmoid to get 0~1 scores. Recommended True for
                cross-query comparison.
            return_scores_only: If True, return scores in input order without
                sorting. Useful when the caller wants to apply its own ranking.

        Returns:
            List of {'index': int, 'score': float}. `index` refers to the position
            in the input `passages` list. Sorted by score desc unless
            return_scores_only=True.
        """
        r = self.sess.post(
            f'{self.base_url}/rerank',
            json={
                'query': query,
                'passages': passages,
                'top_k': top_k,
                'normalize': normalize,
                'return_scores_only': return_scores_only,
            },
            timeout=self.timeout,
        )
        r.raise_for_status()
        return r.json()['results']

    def rerank_with_passages(
        self,
        query: str,
        passages: list[str],
        top_k: Optional[int] = None,
        normalize: bool = True,
    ) -> list[tuple[str, float]]:
        """Convenience wrapper: returns [(passage, score), ...] sorted desc.

        Saves you from writing the index-lookup boilerplate every time.
        """
        hits = self.rerank(query, passages, top_k=top_k, normalize=normalize)
        return [(passages[h['index']], h['score']) for h in hits]

    # ------------------------------------------------------------------
    # batched rerank (multiple queries at once)
    # ------------------------------------------------------------------
    def rerank_batch(
        self,
        queries: list[str],
        passages_list: list[list[str]],
        top_k: Optional[int] = None,
        normalize: bool = True,
    ) -> list[list[dict]]:
        """Rerank multiple queries in a single round trip.

        Args:
            queries: List of query strings.
            passages_list: Same length as `queries`. passages_list[i] is
                the candidate set for queries[i].
            top_k: If set, return top-K per query.
            normalize: Apply sigmoid.

        Returns:
            A list of length len(queries). Each element is a list of
            {'index': int, 'score': float} sorted by score desc.
        """
        if len(queries) != len(passages_list):
            raise ValueError(
                f'queries ({len(queries)}) and passages_list ({len(passages_list)}) '
                f'must have equal length'
            )
        r = self.sess.post(
            f'{self.base_url}/rerank_batch',
            json={
                'queries': queries,
                'passages_list': passages_list,
                'top_k': top_k,
                'normalize': normalize,
            },
            timeout=self.timeout * 3,
        )
        r.raise_for_status()
        return r.json()['results']


# ----------------------------------------------------------------------
# module-level singleton for the common case
# ----------------------------------------------------------------------
default_client = BGERerankerClient()
