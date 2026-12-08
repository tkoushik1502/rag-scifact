"""
Why did reranking hurt? Two hypotheses, each tested on the test claims:

H1  The rerankers were trained on search QUESTIONS paired with passages that
    ANSWER them (MS MARCO-style data). SciFact inputs are CLAIMS, and a third
    of the evidence CONTRADICTS the claim. A reranker that learned "does this
    passage agree with the query?" should do worst on contradicted claims.
    -> compare reranker vs. hybrid separately for SUPPORT / CONTRADICT claims.

H2  The input format is off-distribution: claims aren't questions.
    -> rephrase each claim as "Is it true that <claim>?" and rerank again.
"""
import json
import os

import numpy as np
import torch

from data import DATA_DIR, doc_text, load_corpus, load_qrels, load_queries
from evaluate import evaluate, ndcg_at_k, paired_permutation_test
from rerank import CrossEncoderReranker
from run_rerank import CACHE_DIR, hybrid_run, rerank_run


def claim_labels():
    """query_id -> SUPPORT / CONTRADICT / unlabelled, from SciFact's evidence annotations."""
    out = {}
    with open(os.path.join(DATA_DIR, "queries.jsonl"), encoding="utf-8") as f:
        for q in map(json.loads, f):
            labels = {e["label"] for ev in q["metadata"].values() for e in ev}
            out[q["_id"]] = labels.pop() if len(labels) == 1 else "unlabelled"
    return out


def as_question(claim):
    claim = claim.strip().rstrip(".")
    return f"Is it true that {claim[0].lower() + claim[1:]}?"


def main():
    corpus, queries = load_corpus(), load_queries()
    test = load_qrels("test")
    hybrid = hybrid_run("test", test)
    labels = claim_labels()
    reranked = {}
    for key in ("minilm-ce", "bge-reranker-base"):
        with open(os.path.join(CACHE_DIR, f"rerank_{key}_test.json")) as f:
            reranked[key] = rerank_run(hybrid, json.load(f), 100, 1.0)

    print("--- H1: mean ndcg@10 by claim type")
    print(f"{'claim type':12s} {'n':>4s} {'hybrid':>8s} {'minilm-ce':>10s} {'bge-reranker':>13s}")
    for group in ("SUPPORT", "CONTRADICT", "unlabelled"):
        qs = [q for q in test if labels[q] == group]
        row = [np.mean([ndcg_at_k(run[q], test[q], 10) for q in qs])
               for run in (hybrid, reranked["minilm-ce"], reranked["bge-reranker-base"])]
        print(f"{group:12s} {len(qs):4d} {row[0]:8.4f} {row[1]:10.4f} {row[2]:13.4f}")

    print("\n--- H2: rephrase claims as questions (minilm-ce, top 100, pure reranker order)")
    model = CrossEncoderReranker("minilm-ce", "cuda" if torch.cuda.is_available() else "cpu")
    print(f"example: {queries[next(iter(test))]!r} -> {as_question(queries[next(iter(test))])!r}")
    scores = {q: dict(zip(hybrid[q], model.score(as_question(queries[q]),
                                                   [doc_text(corpus[d]) for d in hybrid[q]]).tolist()))
              for q in test}
    question_run = rerank_run(hybrid, scores, 100, 1.0)
    for name, run in [("claim as-is", reranked["minilm-ce"]), ("claim as question", question_run)]:
        print(f"{name:18s} ndcg@10 {evaluate(run, test)['ndcg@10']:.4f}")
    gain, p = paired_permutation_test(reranked["minilm-ce"], question_run, test)
    print(f"question vs. as-is: {gain:+.4f} (p={p:.4f})")


if __name__ == "__main__":
    main()
