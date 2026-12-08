"""
Compare four embedding models against BM25 on the SciFact test claims, then
look at per-claim wins and losses between the best dense model and BM25.

Saves results/dense.json (metrics) and results/runs/<method>_<split>.json
(top-100 rankings), which the hybrid-search step reuses.
"""
import json
import os
import time

import torch

from bm25 import BM25
from data import doc_text, load_corpus, load_qrels, load_queries
from dense import MODELS, DenseRetriever
from evaluate import evaluate, ndcg_at_k

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
RUNS_DIR = os.path.join(RESULTS_DIR, "runs")


def save_run(name, split, run):
    os.makedirs(RUNS_DIR, exist_ok=True)
    with open(os.path.join(RUNS_DIR, f"{name}_{split}.json"), "w") as f:
        json.dump(run, f)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    corpus, queries = load_corpus(), load_queries()
    splits = {s: load_qrels(s) for s in ("train", "test")}
    ids = list(corpus)
    texts = [doc_text(corpus[d]) for d in ids]

    runs, results = {}, {}
    bm25 = BM25().index(ids, texts)
    for split, qrels in splits.items():
        runs[("bm25", split)] = {q: [d for d, _ in bm25.search(queries[q], 100)] for q in qrels}
        save_run("bm25", split, runs[("bm25", split)])
    results["bm25"] = evaluate(runs[("bm25", "test")], splits["test"])

    for key in MODELS:
        model = DenseRetriever(key, device)
        model.index(ids, texts)
        for split, qrels in splits.items():
            qids = list(qrels)
            t0 = time.time()
            hits = model.search_batch([queries[q] for q in qids], 100)
            per_query_ms = (time.time() - t0) / len(qids) * 1000
            runs[(key, split)] = {q: [d for d, _ in h] for q, h in zip(qids, hits)}
            save_run(key, split, runs[(key, split)])
        m = evaluate(runs[(key, "test")], splits["test"])
        m.update(params_m=model.n_params / 1e6, dim=model.emb.shape[1], query_ms=per_query_ms,
                 index_s=model.index_seconds)
        results[key] = m
        idx = f"{model.index_seconds:.0f}s" if model.index_seconds else "cached"
        print(f"{key:10s} {model.n_params / 1e6:5.0f}M params | dim {model.emb.shape[1]} | "
              f"ndcg@10 {m['ndcg@10']:.4f} | recall@10 {m['recall@10']:.4f} | recall@100 {m['recall@100']:.4f} | "
              f"index {idx} | {per_query_ms:.1f} ms/query")
        del model
        torch.cuda.empty_cache()

    b = results["bm25"]
    print(f"{'bm25':10s}  ---        |          | ndcg@10 {b['ndcg@10']:.4f} | recall@10 {b['recall@10']:.4f} | "
          f"recall@100 {b['recall@100']:.4f}")
    with open(os.path.join(RESULTS_DIR, "dense.json"), "w") as f:
        json.dump(results, f, indent=2)

    # Where does the best dense model win or lose against BM25, claim by claim?
    best = max(MODELS, key=lambda k: results[k]["ndcg@10"])
    test = splits["test"]
    diff = {q: ndcg_at_k(runs[(best, "test")][q], test[q], 10) - ndcg_at_k(runs[("bm25", "test")][q], test[q], 10)
            for q in test}
    wins = sum(d > 0 for d in diff.values())
    losses = sum(d < 0 for d in diff.values())
    print(f"\n{best} vs bm25, per claim (ndcg@10): {best} better on {wins}, "
          f"bm25 better on {losses}, tied on {len(test) - wins - losses}")
    for label, qs in [(f"{best} wins most", sorted(diff, key=diff.get, reverse=True)[:3]),
                      ("bm25 wins most", sorted(diff, key=diff.get)[:3])]:
        print(f"\n--- {label}")
        for q in qs:
            rel = next(iter(test[q]))
            rank = {m: (runs[(m, "test")][q].index(rel) + 1 if rel in runs[(m, "test")][q] else ">100")
                    for m in ("bm25", best)}
            print(f"claim: {queries[q]}\n  relevant: {corpus[rel]['title']}\n"
                  f"  rank of relevant doc: bm25 {rank['bm25']}, {best} {rank[best]}")


if __name__ == "__main__":
    main()
