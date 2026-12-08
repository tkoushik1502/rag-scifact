"""
Loaders for the BEIR-format SciFact dataset.

corpus.jsonl   5,183 scientific abstracts  {_id, title, text}
queries.jsonl  scientific claims           {_id, text}
qrels/*.tsv    which abstracts are relevant to which claim (the answer key)

python data.py prints dataset statistics.
"""
import csv
import json
import os
from collections import Counter

DATA_DIR = os.path.join(os.path.dirname(__file__), "data", "scifact")


def load_corpus():
    """doc_id -> {"title", "text"}"""
    corpus = {}
    with open(os.path.join(DATA_DIR, "corpus.jsonl"), encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            corpus[d["_id"]] = {"title": d["title"], "text": d["text"]}
    return corpus


def load_queries():
    """query_id -> claim text"""
    with open(os.path.join(DATA_DIR, "queries.jsonl"), encoding="utf-8") as f:
        return {q["_id"]: q["text"] for q in map(json.loads, f)}


def load_qrels(split):
    """query_id -> {doc_id: relevance}. split is "train" (for tuning) or "test" (for reporting)."""
    qrels = {}
    with open(os.path.join(DATA_DIR, "qrels", f"{split}.tsv"), encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            qrels.setdefault(row["query-id"], {})[row["corpus-id"]] = int(row["score"])
    return qrels


def doc_text(doc):
    # Titles carry a lot of signal in scientific text, so search over both.
    return f"{doc['title']}. {doc['text']}"


if __name__ == "__main__":
    corpus, queries = load_corpus(), load_queries()
    lengths = sorted(len(doc_text(d).split()) for d in corpus.values())
    print(f"corpus: {len(corpus):,} abstracts | words per doc: median {lengths[len(lengths) // 2]}, "
          f"95th pct {lengths[int(len(lengths) * 0.95)]}, max {lengths[-1]}")
    q_lengths = sorted(len(t.split()) for t in queries.values())
    print(f"queries: {len(queries):,} claims | words per claim: median {q_lengths[len(q_lengths) // 2]}")
    for split in ("train", "test"):
        qrels = load_qrels(split)
        n_rel = Counter(len(v) for v in qrels.values())
        print(f"{split}: {len(qrels)} labelled queries | relevant docs per query: {dict(sorted(n_rel.items()))}")
    qid = next(iter(load_qrels("test")))
    print(f"\nexample claim: {queries[qid]!r}")
    for did in load_qrels("test")[qid]:
        print(f"relevant doc {did}: {corpus[did]['title']!r}")
