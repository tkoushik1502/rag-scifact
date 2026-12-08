"""
Retrieval metrics. Each takes a ranked list of doc ids for one query and that
query's relevance labels, and the evaluate() helper averages over queries.

recall@k  what fraction of the relevant docs made it into the top k?
          (for RAG: did the generator even get a chance to see the evidence?)
mrr@k     1 / rank of the first relevant doc (how far down is the first hit?)
ndcg@k    rewards relevant docs near the top, with a log discount per rank,
          normalised so a perfect ranking scores 1.0. BEIR's headline metric.
"""
import math


def recall_at_k(ranked, rels, k):
    relevant = {d for d, r in rels.items() if r > 0}
    return len(relevant & set(ranked[:k])) / len(relevant)


def mrr_at_k(ranked, rels, k):
    for i, d in enumerate(ranked[:k]):
        if rels.get(d, 0) > 0:
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at_k(ranked, rels, k):
    dcg = sum(rels.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked[:k]))
    ideal = sorted(rels.values(), reverse=True)[:k]
    idcg = sum(r / math.log2(i + 2) for i, r in enumerate(ideal))
    return dcg / idcg


def paired_permutation_test(run_a, run_b, qrels, k=10, n=10000, seed=0):
    """Is run_b's mean nDCG@k gain over run_a real, or could it be luck?

    Null hypothesis: the two systems are interchangeable, so for each query the
    sign of (b - a) is a coin flip. Randomly flip signs n times and count how
    often the shuffled mean gain is at least as large as the observed one.
    That fraction is the (two-sided) p-value.
    """
    import numpy as np
    diffs = np.array([ndcg_at_k(run_b[q], qrels[q], k) - ndcg_at_k(run_a[q], qrels[q], k) for q in qrels])
    observed = abs(diffs.mean())
    signs = np.random.default_rng(seed).choice([-1, 1], size=(n, len(diffs)))
    return diffs.mean(), float((np.abs((signs * diffs).mean(axis=1)) >= observed).mean())


def evaluate(run, qrels, ks=(1, 10, 100)):
    """run: query_id -> ranked doc ids. Averages each metric over the labelled queries."""
    out = {}
    for k in ks:
        out[f"ndcg@{k}"] = sum(ndcg_at_k(run[q], qrels[q], k) for q in qrels) / len(qrels)
        out[f"recall@{k}"] = sum(recall_at_k(run[q], qrels[q], k) for q in qrels) / len(qrels)
    out["mrr@10"] = sum(mrr_at_k(run[q], qrels[q], 10) for q in qrels) / len(qrels)
    return out
