"""
The full fact-checking pipeline for one live claim, using only the settings
chosen in steps 2-8:

    claim -> BM25 top-100  \
                            RRF (k=5, weights 0.3 / 0.7) -> top-3 abstracts -> Qwen3-4B NF4 -> verdict + cited explanation
    claim -> bge-base top-100 /

No reranker (step 6: it hurt). Top-3, not top-5 (step 7: more context hurt).

    python pipeline.py        # checks the live pipeline reproduces the saved test rankings
"""
import json
import os
import time

from bm25 import BM25
from data import doc_text, load_corpus
from dense import DenseRetriever
from generate import Generator, parse
from hybrid import rrf
from run_rerank import HYBRID, RUNS_DIR


class FactChecker:
    def __init__(self, generator="qwen3-4b-nf4", k=3, device="cuda"):
        t0 = time.time()
        self.k = k
        self.corpus = load_corpus()
        ids = list(self.corpus)
        texts = [doc_text(self.corpus[d]) for d in ids]
        self.bm25 = BM25().index(ids, texts)                       # ~seconds, in memory
        self.dense = DenseRetriever("bge-base", device).index(ids, texts)  # embeddings from cache/
        self.generator = Generator(generator, device) if generator else None
        self.load_seconds = time.time() - t0

    def retrieve(self, claim, depth=100):
        """-> fused ranking of doc ids (best first), as in step 5."""
        bm25 = [d for d, _ in self.bm25.search(claim, depth)]
        dense = [d for d, _ in self.dense.search(claim, depth)]
        return rrf([bm25, dense], **HYBRID)

    def check(self, claim):
        """Yield (state dict) updates: first the retrieved abstracts, then the answer as it streams."""
        t0 = time.time()
        docs = self.retrieve(claim)[:self.k]
        abstracts = [(self.corpus[d]["title"], self.corpus[d]["text"]) for d in docs]
        state = dict(docs=docs, abstracts=abstracts, retrieve_seconds=time.time() - t0, text="", done=False)
        yield state
        t1 = time.time()
        for text in self.generator.stream(self.generator.prompt_text(claim, abstracts)):
            state["text"] = text
            yield state
        state.update(parse(state["text"], docs), done=True, generate_seconds=time.time() - t1)
        yield state


def main():
    """Sanity check: the live retriever must give the same top-3 as the saved step-5 runs."""
    fc = FactChecker(generator=None)
    with open(os.path.join(RUNS_DIR, "bm25_test.json")) as f:
        saved_bm25 = json.load(f)
    with open(os.path.join(RUNS_DIR, "bge-base_test.json")) as f:
        saved_dense = json.load(f)
    queries = {q["_id"]: q["text"] for q in map(json.loads, open(
        os.path.join(os.path.dirname(__file__), "data", "scifact", "queries.jsonl"), encoding="utf-8"))}
    qids = sorted(saved_bm25, key=int)
    same = sum(fc.retrieve(queries[q])[:3] == rrf([saved_bm25[q], saved_dense[q]], **HYBRID)[:3] for q in qids)
    print(f"loaded in {fc.load_seconds:.1f} s; live top-3 matches saved runs on {same}/{len(qids)} test claims")


if __name__ == "__main__":
    main()
