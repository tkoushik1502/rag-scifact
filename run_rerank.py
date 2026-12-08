"""
Rerank the tuned hybrid top-100 with two cross-encoders.

1. Score every (claim, candidate) pair once and cache it: cache/rerank_<model>_<split>.json.
   Train uses a fixed 200-claim subset to keep scoring time down.
2. On train: tune rerank depth N (rerank only the top N) and a blend weight
   that mixes the reranker's ranking with the hybrid ranking via RRF.
3. On test: evaluate each reranker once, plus significance vs. hybrid.
"""
import json
import os
import random
import time

import torch

from data import doc_text, load_corpus, load_qrels, load_queries
from evaluate import evaluate, paired_permutation_test
from hybrid import rrf
from rerank import RERANKERS, CrossEncoderReranker

ROOT = os.path.dirname(__file__)
RUNS_DIR = os.path.join(ROOT, "results", "runs")
CACHE_DIR = os.path.join(ROOT, "cache")
HYBRID = dict(k=5, weights=[0.3, 0.7])  # tuned in step 5: bm25 0.3, bge-base 0.7
DEPTHS = [5, 10, 20, 50, 100]
BLENDS = [1.0, 0.8, 0.6, 0.5]  # reranker's share of the vote; 1.0 = pure reranker order


def hybrid_run(split, qids):
    runs = []
    for m in ("bm25", "bge-base"):
        with open(os.path.join(RUNS_DIR, f"{m}_{split}.json")) as f:
            runs.append(json.load(f))
    return {q: rrf([r[q] for r in runs], **HYBRID) for q in qids}


def cached_scores(reranker_key, split, qids, hybrid, corpus, queries, device):
    """query -> {doc: score} for the hybrid top-100; computed once, then read from disk."""
    path = os.path.join(CACHE_DIR, f"rerank_{reranker_key}_{split}.json")
    if os.path.exists(path):
        with open(path) as f:
            cache = json.load(f)
        if all(q in cache for q in qids):
            return cache, None
    model = CrossEncoderReranker(reranker_key, device)
    cache, t0 = {}, time.time()
    for q in qids:
        docs = hybrid[q]
        scores = model.score(queries[q], [doc_text(corpus[d]) for d in docs])
        cache[q] = dict(zip(docs, scores.tolist()))
    ms_per_query = (time.time() - t0) / len(qids) * 1000
    os.makedirs(CACHE_DIR, exist_ok=True)
    with open(path, "w") as f:
        json.dump(cache, f)
    print(f"{reranker_key}: {model.n_params / 1e6:.0f}M params, scored 100 candidates in "
          f"{ms_per_query:.0f} ms/query")
    del model
    torch.cuda.empty_cache()
    return cache, ms_per_query


def rerank_run(hybrid, scores, depth, blend):
    run = {}
    for q, ranking in hybrid.items():
        top, rest = ranking[:depth], ranking[depth:]
        reranked = sorted(top, key=lambda d: scores[q][d], reverse=True)
        if blend < 1.0:
            # Let the original hybrid order keep part of the vote.
            reranked = rrf([reranked, top], weights=[blend, 1 - blend], k=HYBRID["k"])
        run[q] = reranked + rest  # docs below the depth keep their hybrid order
    return run


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    corpus, queries = load_corpus(), load_queries()
    train, test = load_qrels("train"), load_qrels("test")
    train_ids = sorted(train)
    random.Random(0).shuffle(train_ids)
    train = {q: train[q] for q in train_ids[:200]}

    hybrid = {"train": hybrid_run("train", train), "test": hybrid_run("test", test)}
    base_test = evaluate(hybrid["test"], test)
    print(f"hybrid (no rerank) test ndcg@10 {base_test['ndcg@10']:.4f} | mrr@10 {base_test['mrr@10']:.4f}\n")

    results = {"hybrid": base_test}
    for key in RERANKERS:
        tr, _ = cached_scores(key, "train", list(train), hybrid["train"], corpus, queries, device)
        te, ms = cached_scores(key, "test", list(test), hybrid["test"], corpus, queries, device)

        print(f"--- {key}: train ndcg@10 (rows: depth N, cols: reranker share)")
        print("N     " + "  ".join(f"{b:<6}" for b in BLENDS))
        best = None
        for depth in DEPTHS:
            row = []
            for blend in BLENDS:
                s = evaluate(rerank_run(hybrid["train"], tr, depth, blend), train)["ndcg@10"]
                row.append(s)
                if best is None or s > best[0]:
                    best = (s, depth, blend)
            print(f"{depth:<5} " + "  ".join(f"{s:.4f}" for s in row))
        _, depth, blend = best
        print(f"best on train: N={depth}, reranker share {blend}\n")

        for name, d, b in [(f"{key} (N=100, pure)", 100, 1.0), (f"{key} (N={depth}, share {blend}, tuned)", depth, blend)]:
            run = rerank_run(hybrid["test"], te, d, b)
            m = evaluate(run, test)
            gain, p = paired_permutation_test(hybrid["test"], run, test)
            m.update(gain_vs_hybrid=gain, p_value=p)
            results[name] = m
            print(f"TEST {name:45s} ndcg@10 {m['ndcg@10']:.4f} | recall@10 {m['recall@10']:.4f} | "
                  f"mrr@10 {m['mrr@10']:.4f} | vs hybrid {gain:+.4f} (p={p:.4f})")
        if ms:
            print(f"     latency: ~{ms:.0f} ms per claim to rerank 100 candidates")
        print()

    with open(os.path.join(ROOT, "results", "rerank.json"), "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
