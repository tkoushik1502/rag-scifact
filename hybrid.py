"""
Two ways to merge rankings from different retrievers.

Reciprocal Rank Fusion (RRF) uses only ranks:
    score(d) = sum over retrievers i of  w_i / (k + rank_i(d))
A doc ranked 1st adds w/(k+1); one a retriever didn't return at all adds 0.
k damps the gap between top ranks: small k = "trust each list's #1 a lot",
large k = "a doc found by both lists beats one ranked high by only one".

Score fusion uses the raw scores, rescaled per query to [0, 1]:
    score(d) = alpha * dense(d) + (1 - alpha) * bm25(d)
BM25 scores are unbounded (0 to ~50+) while cosine is in [-1, 1], so without
rescaling one retriever would drown the other out.
"""
from collections import defaultdict

import numpy as np


def rrf(rankings, weights=None, k=60, top=100):
    """rankings: list of ranked doc-id lists for one query. Returns fused ranked ids."""
    weights = weights or [1.0] * len(rankings)
    scores = defaultdict(float)
    for ranking, w in zip(rankings, weights):
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] += w / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)[:top]


def minmax(x):
    lo, hi = x.min(), x.max()
    return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)


def score_fusion(bm25_scores, dense_scores, alpha, doc_ids, top=100):
    """bm25_scores, dense_scores: score of every doc for one query (same doc order)."""
    fused = alpha * minmax(dense_scores) + (1 - alpha) * minmax(bm25_scores)
    best = np.argpartition(-fused, top)[:top]
    best = best[np.argsort(-fused[best])]
    return [doc_ids[i] for i in best]
