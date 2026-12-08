"""
BM25 experiments on SciFact.

1. Text-processing ablation: does stemming / stopword removal help?
2. Tune k1 and b on the TRAIN queries only.
3. Report the tuned setting once on the TEST queries.

Tuning on the test set would make the reported number optimistic: we'd be
picking whichever setting happened to fit those 300 queries best.
"""
import itertools
import json
import os
import time

from bm25 import BM25
from data import doc_text, load_corpus, load_qrels, load_queries
from evaluate import evaluate

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")


def run(model, queries, qrels, k=100):
    return {q: [d for d, _ in model.search(queries[q], k)] for q in qrels}


def main():
    corpus, queries = load_corpus(), load_queries()
    train, test = load_qrels("train"), load_qrels("test")
    ids = list(corpus)
    texts = [doc_text(corpus[d]) for d in ids]

    print("--- text processing (k1=0.9, b=0.4), train queries")
    for stem, stop in [(False, False), (False, True), (True, False), (True, True)]:
        t0 = time.time()
        model = BM25(stem=stem, stopwords=stop).index(ids, texts)
        m = evaluate(run(model, queries, train), train)
        print(f"stem={stem!s:5} stopwords={stop!s:5} | ndcg@10 {m['ndcg@10']:.4f} | "
              f"recall@100 {m['recall@100']:.4f} | vocab {len(model.postings):,} | {time.time() - t0:.1f}s")

    print("\n--- k1 / b grid search, train queries")
    model = BM25().index(ids, texts)
    best = None
    for k1, b in itertools.product([0.5, 0.9, 1.2, 1.5, 2.0], [0.2, 0.4, 0.6, 0.75, 0.9]):
        model.k1, model.b = k1, b  # k1/b are only used at query time, so no re-index needed
        score = evaluate(run(model, queries, train), train)["ndcg@10"]
        if best is None or score > best[0]:
            best = (score, k1, b)
        print(f"k1={k1:<4} b={b:<4} ndcg@10 {score:.4f}")
    print(f"best on train: k1={best[1]} b={best[2]} ndcg@10 {best[0]:.4f}")

    print("\n--- test queries (reported once)")
    results = {}
    for name, (k1, b) in [("default (k1=0.9, b=0.4)", (0.9, 0.4)), (f"tuned (k1={best[1]}, b={best[2]})", best[1:])]:
        model.k1, model.b = k1, b
        t0 = time.time()
        m = evaluate(run(model, queries, test), test)
        ms = (time.time() - t0) / len(test) * 1000
        results[name] = m
        print(f"{name}: " + " | ".join(f"{k} {v:.4f}" for k, v in m.items()) + f" | {ms:.1f} ms/query")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "bm25.json"), "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
