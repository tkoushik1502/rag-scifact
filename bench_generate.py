"""
Clean latency / memory measurement for the generators, separate from the
evaluation runs (those shared the GPU with other apps, so their timings are noisy).

Batch size 1 (one user at a time, like the demo), k = 3 abstracts, 20 test claims,
after 2 warm-up claims. Run it when nothing else is using the GPU.

    python bench_generate.py
"""
import time

import numpy as np
import torch

from data import load_corpus, load_qrels, load_queries
from generate import GENERATORS, Generator
from run_rerank import hybrid_run

N, WARMUP, K = 20, 2, 3


def main():
    corpus, queries, test = load_corpus(), load_queries(), load_qrels("test")
    hybrid = hybrid_run("test", test)
    qids = sorted(test, key=int)[:N + WARMUP]
    for key in GENERATORS:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        gen = Generator(key)
        weights = torch.cuda.memory_allocated() / 1e9
        secs, toks, prompt_lens = [], [], []
        for i, q in enumerate(qids):
            abstracts = [(corpus[d]["title"], corpus[d]["text"]) for d in hybrid[q][:K]]
            prompt = gen.prompt_text(queries[q], abstracts)
            _, n, s = gen.generate([prompt])
            if i >= WARMUP:
                secs.append(s)
                toks.append(n)
                prompt_lens.append(len(gen.tokenizer(prompt)["input_ids"]))
        print(f"{key:14s} weights {weights:.2f} GB | peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB | "
              f"{np.mean(secs):.2f} s/claim | {sum(toks) / sum(secs):.1f} tok/s | "
              f"{np.mean(toks):.0f} output / {np.mean(prompt_lens):.0f} prompt tokens")
        del gen


if __name__ == "__main__":
    main()
