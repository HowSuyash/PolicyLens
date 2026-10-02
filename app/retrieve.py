"""Hybrid retrieval: BM25 + dense vectors, fused with Reciprocal Rank Fusion,
then re-scored by a cross-encoder reranker.

`mode` exists so the eval script can run ablations:
  vector | bm25 | hybrid | hybrid+rerank (default)
"""
from __future__ import annotations

import math
import time
from functools import lru_cache

from . import config
from .store import get_store


@lru_cache(maxsize=1)
def reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(config.RERANK_MODEL)


def _sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def rrf(rankings: list[list[str]], k: int = config.RRF_K) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def retrieve(query: str, top_n: int = config.TOP_N, mode: str = "hybrid+rerank",
             doc_ids: list[str] | None = None, trace: dict | None = None,
             expansions: list[str] | None = None) -> list[dict]:
    """Return top chunks as dicts with `score` (0-1 relevance when reranked).

    `expansions` are extra search phrases (policy vocabulary from query understanding).
    If `trace` is given, it is filled with per-stage counts and timings (shown in the UI).
    """
    trace = trace if trace is not None else {}
    candidates = search_candidates(query, mode, doc_ids, trace, expansions)
    if mode == "hybrid+rerank":
        candidates = rerank(rerank_query(query, expansions), candidates, trace)
    trace["kept"] = min(top_n, len(candidates))
    return candidates[:top_n]


def rerank_query(query: str, expansions: list[str] | None) -> str:
    """The reranker sees the policy vocabulary too, so paraphrases ("pen drive") score like the policy's terms."""
    return f"{query} ({'; '.join(expansions)})" if expansions else query


def search_candidates(query: str, mode: str = "hybrid+rerank", doc_ids: list[str] | None = None,
                      trace: dict | None = None, expansions: list[str] | None = None) -> list[dict]:
    """Stage 1: cheap recall. Vector and/or BM25, fused with RRF.

    With `expansions`, an extra vector search runs on the expanded query and BM25
    searches the policy vocabulary as well; all rankings are fused together.
    """
    store = get_store()
    k = config.CANDIDATES_K
    trace = trace if trace is not None else {}
    t0 = time.perf_counter()
    expanded = f"{query} {' '.join(expansions)}" if expansions else None

    if mode == "vector":
        ranked = [(c, None) for c in store.vector_search(query, k, doc_ids)]
    elif mode == "bm25":
        ranked = [(c, None) for c in store.bm25_search(query, k, doc_ids)]
    else:
        vec = store.vector_search(query, k, doc_ids)
        kw = store.bm25_search(expanded or query, k, doc_ids)
        rankings = [vec, kw]
        if expanded:
            rankings.append(store.vector_search(expanded, k, doc_ids))
        ranked = rrf(rankings)
        trace.update(vector_hits=len(vec), keyword_hits=len(kw), overlap=len(set(vec) & set(kw)))

    candidates = []
    for cid, s in ranked[:k]:
        if c := store.get_chunk(cid):
            c["score"] = None if s is None else round(s, 4)
            candidates.append(c)
    trace.update(candidates=len(candidates), search_ms=round((time.perf_counter() - t0) * 1000))
    return candidates


def rerank(query: str, candidates: list[dict], trace: dict | None = None) -> list[dict]:
    """Stage 2: precise scoring. A cross-encoder reads (query, chunk) pairs; scores are 0-1."""
    if not candidates:
        return candidates
    trace = trace if trace is not None else {}
    t1 = time.perf_counter()
    raw = [float(s) for s in reranker().predict([(query, c["text"]) for c in candidates])]
    # Depending on library version, scores are logits or already sigmoid-ed.
    scores = raw if all(0.0 <= s <= 1.0 for s in raw) else [_sigmoid(s) for s in raw]
    for c, s in zip(candidates, scores):
        c["score"] = round(s, 4)
    candidates.sort(key=lambda c: c["score"], reverse=True)
    trace["rerank_ms"] = round((time.perf_counter() - t1) * 1000)
    return candidates
