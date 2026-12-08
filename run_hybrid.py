"""
Hybrid search experiments. All settings are tuned on the TRAIN claims; each
method is then evaluated once on TEST.

Reuses the top-100 rankings saved by run_dense.py for RRF, and recomputes full
score vectors (BM25 + cached bge-base embeddings) for score fusion.
"""
import json
import os

import numpy as np
import torch

from bm25 import BM25
from data import doc_text, load_corpus, load_qrels, load_queries
from dense import DenseRetriever
from evaluate import evaluate, ndcg_at_k, paired_permutation_test
from hybrid import rrf, score_fusion

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
RUNS_DIR = os.path.join(RESULTS_DIR, "runs")


def load_run(name, split):
    with open(os.path.join(RUNS_DIR, f"{name}_{split}.json")) as f:
        return json.load(f)


def fuse_runs(runs, qrels, **kw):
    return {q: rrf([r[q] for r in runs], **kw) for q in qrels}


def main():
    corpus, queries = load_corpus(), load_queries()
    qrels = {s: load_qrels(s) for s in ("train", "test")}
    runs = {(m, s): load_run(m, s) for m in ("bm25", "bge-base", "e5-base") for s in qrels}
    ndcg = lambda run, s: evaluate(run, qrels[s])["ndcg@10"]

    # --- RRF: tune k and the dense weight on train
    print("--- RRF bm25 + bge-base, train ndcg@10 (rows: k, cols: dense weight)")
    weights = [0.5, 0.6, 0.7, 0.8]
    print("k     " + "  ".join(f"w={w}" for w in weights))
    best_rrf = None
    for k in [1, 2, 3, 5, 10, 20, 40, 60, 100]:
        row = []
        for w in weights:
            run = fuse_runs([runs[("bm25", "train")], runs[("bge-base", "train")]], qrels["train"],
                            weights=[1 - w, w], k=k)
            score = ndcg(run, "train")
            row.append(score)
            if best_rrf is None or score > best_rrf[0]:
                best_rrf = (score, k, w)
        print(f"{k:<5} " + "  ".join(f"{s:.4f}" for s in row))
    print(f"best: k={best_rrf[1]} dense weight={best_rrf[2]} ({best_rrf[0]:.4f})")

    # --- Score fusion: needs every doc's score, not just the top-100 ranks
    ids = list(corpus)
    texts = [doc_text(corpus[d]) for d in ids]
    bm25 = BM25().index(ids, texts)
    dense = DenseRetriever("bge-base", "cuda" if torch.cuda.is_available() else "cpu")
    dense.index(ids, texts)  # loads the cached embeddings from step 4
    full = {}
    for s in qrels:
        qids = list(qrels[s])
        q_emb = dense.encode([queries[q] for q in qids], dense.spec["q_prefix"])
        dense_scores = q_emb @ dense.emb.T
        full[s] = {q: (bm25.scores(queries[q]), dense_scores[i]) for i, q in enumerate(qids)}

    def fusion_run(s, alpha):
        return {q: score_fusion(b, d, alpha, ids) for q, (b, d) in full[s].items()}

    print("\n--- score fusion bm25 + bge-base, train ndcg@10")
    best_sf = None
    for alpha in np.round(np.arange(0.0, 1.01, 0.1), 1):
        score = ndcg(fusion_run("train", alpha), "train")
        print(f"alpha={alpha:.1f} (dense share) ndcg@10 {score:.4f}")
        if best_sf is None or score > best_sf[0]:
            best_sf = (score, alpha)
    print(f"best: alpha={best_sf[1]} ({best_sf[0]:.4f})")

    # --- Test: each method once
    _, k, w = best_rrf
    test_runs = {
        "BM25": runs[("bm25", "test")],
        "bge-base": runs[("bge-base", "test")],
        "RRF bm25+bge-base (k=60, equal weights, untuned)":
            fuse_runs([runs[("bm25", "test")], runs[("bge-base", "test")]], qrels["test"]),
        f"RRF bm25+bge-base (k={k}, dense weight {w}, tuned)":
            fuse_runs([runs[("bm25", "test")], runs[("bge-base", "test")]], qrels["test"], weights=[1 - w, w], k=k),
        f"score fusion bm25+bge-base (alpha={best_sf[1]}, tuned)": fusion_run("test", best_sf[1]),
        "RRF bge-base+e5-base (two dense models)":
            fuse_runs([runs[("bge-base", "test")], runs[("e5-base", "test")]], qrels["test"]),
        "RRF bm25+bge-base+e5-base":
            fuse_runs([runs[(m, "test")] for m in ("bm25", "bge-base", "e5-base")], qrels["test"]),
    }
    print("\n--- test (300 claims)")
    results = {}
    for name, run in test_runs.items():
        m = evaluate(run, qrels["test"])
        results[name] = m
        print(f"{name:52s} ndcg@10 {m['ndcg@10']:.4f} | recall@10 {m['recall@10']:.4f} | "
              f"recall@100 {m['recall@100']:.4f} | mrr@10 {m['mrr@10']:.4f}")
    with open(os.path.join(RESULTS_DIR, "hybrid.json"), "w") as f:
        json.dump(results, f, indent=2)

    print("\n--- significance vs. bge-base alone (paired permutation test, 10,000 shuffles)")
    for name, run in test_runs.items():
        if name in ("bge-base", "BM25"):
            continue
        gain, p = paired_permutation_test(test_runs["bge-base"], run, qrels["test"])
        print(f"{name:52s} gain {gain:+.4f} | p = {p:.4f}{'  (significant at 0.05)' if p < 0.05 else ''}")

    # How correlated are the errors? Count claims where each method misses the
    # relevant doc entirely in its top 10.
    test = qrels["test"]
    miss = {m: {q for q in test if ndcg_at_k(runs[(m, "test")][q], test[q], 10) == 0}
            for m in ("bm25", "bge-base", "e5-base")}
    print(f"\nclaims with nothing relevant in top 10: bm25 {len(miss['bm25'])}, "
          f"bge-base {len(miss['bge-base'])}, e5-base {len(miss['e5-base'])}")
    print(f"missed by both bm25 and bge-base: {len(miss['bm25'] & miss['bge-base'])}")
    print(f"missed by both bge-base and e5-base: {len(miss['bge-base'] & miss['e5-base'])}")


if __name__ == "__main__":
    main()
