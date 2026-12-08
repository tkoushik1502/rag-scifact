"""
Generate a verdict + cited explanation for every test claim and score the verdicts.

Retrieval = the tuned hybrid from step 5 (no reranker, see step 6). The top-k
abstracts go into the prompt. Gold verdicts come from SciFact's annotations:
SUPPORT (124 claims), CONTRADICT (64), NOT ENOUGH INFO (112: the cited abstract
doesn't settle the claim).

Configs (model, k): k = 0 is the closed-book baseline: no retrieval, the model
answers from what it memorised in pre-training. Comparing it with k > 0 measures
what retrieval actually adds.

Outputs are appended line by line to results/generations/<model>_k<k>.jsonl, so an
interrupted run resumes where it stopped. Metrics: results/generation.json.

    python run_generate.py                      # all configs
    python run_generate.py --model qwen3-1.7b --k 3 --limit 10
"""
import argparse
import json
import os
import random
from collections import Counter

import numpy as np
import torch

from data import load_corpus, load_qrels, load_queries
from generate import DEFAULT_PROMPT, PROMPTS, VERDICTS, Generator, parse
from run_rerank import ROOT, hybrid_run

OUT_DIR = os.path.join(ROOT, "results", "generations")
CONFIGS = [("qwen3-4b-nf4", 0), ("qwen3-4b-nf4", 3), ("qwen3-1.7b", 3), ("qwen3-4b-nf4", 5)]


def gold_verdicts():
    with open(os.path.join(ROOT, "data", "scifact", "queries.jsonl"), encoding="utf-8") as f:
        out = {}
        for q in map(json.loads, f):
            labels = {e["label"] for ev in q["metadata"].values() for e in ev}
            out[q["_id"]] = labels.pop() if len(labels) == 1 else "NOT ENOUGH INFO"
    return out


def run_config(gen, k, qids, queries, corpus, hybrid, batch_size, path, prompt):
    done = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            done = {r["query_id"]: r for r in map(json.loads, f)}
    todo = [q for q in qids if q not in done]
    items = []
    for q in todo:
        docs = hybrid[q][:k]
        abstracts = [(corpus[d]["title"], corpus[d]["text"]) for d in docs]
        items.append((q, docs, gen.prompt_text(queries[q], abstracts, prompt)))
    items.sort(key=lambda x: len(x[2]))  # similar lengths per batch = less padding
    with open(path, "a", encoding="utf-8") as f:
        for i in range(0, len(items), batch_size):
            batch = items[i:i + batch_size]
            outputs, n_tok, secs = gen.generate([p for _, _, p in batch])
            for (q, docs, prompt), text in zip(batch, outputs):
                rec = dict(query_id=q, context=docs, output=text, **parse(text, docs),
                           prompt_tokens=len(gen.tokenizer(prompt)["input_ids"]),
                           batch_seconds=secs / len(batch), batch_tokens=n_tok / len(batch))
                f.write(json.dumps(rec) + "\n")
                done[q] = rec
            f.flush()
            print(f"  {len(done)}/{len(qids)}  {n_tok / secs:.1f} tok/s", end="\r")
    print()
    return [done[q] for q in qids]


def score(records, gold, qrels):
    y = [gold[r["query_id"]] for r in records]
    p = [r["verdict"] or "UNPARSED" for r in records]
    per_class = {}
    for c in VERDICTS:
        tp = sum(a == c and b == c for a, b in zip(y, p))
        prec = tp / max(1, sum(b == c for b in p))
        rec = tp / max(1, sum(a == c for a in y))
        per_class[c] = dict(precision=prec, recall=rec,
                            f1=2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    answered = [r for r in records if r["verdict"] in ("SUPPORT", "CONTRADICT")]
    # Is the evidence abstract in the prompt at all? Separates retrieval misses from reasoning misses.
    in_ctx = [any(d in qrels[r["query_id"]] for d in r["context"]) for r in records]
    labelled = [i for i, r in enumerate(records) if gold[r["query_id"]] != "NOT ENOUGH INFO"]
    acc_given = lambda flag: np.mean([y[i] == p[i] for i in labelled if in_ctx[i] == flag] or [np.nan])
    return dict(
        n=len(records),
        format_ok=np.mean([r["verdict"] is not None for r in records]),
        accuracy=np.mean([a == b for a, b in zip(y, p)]),
        macro_f1=np.mean([v["f1"] for v in per_class.values()]),
        per_class=per_class,
        confusion={f"{a} -> {b}": n for (a, b), n in sorted(Counter(zip(y, p)).items())},
        answered_with_citation=np.mean([len(r["cited"]) > 0 for r in answered]) if answered else None,
        invalid_citation_rate=np.mean([len(r["invalid_citations"]) > 0 for r in records]),
        evidence_in_context=np.mean([in_ctx[i] for i in labelled]),
        accuracy_labelled_evidence_in_context=acc_given(True),
        accuracy_labelled_evidence_missing=acc_given(False),
        mean_prompt_tokens=np.mean([r["prompt_tokens"] for r in records]),
        seconds_per_claim=np.mean([r["batch_seconds"] for r in records]),
        output_tokens_per_claim=np.mean([r["batch_tokens"] for r in records]),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--k", type=int)
    ap.add_argument("--limit", type=int, help="only the first N test claims (smoke test)")
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--split", default="test", help="'train' = a fixed 60-claim sample for prompt development")
    ap.add_argument("--prompt", default=DEFAULT_PROMPT, choices=list(PROMPTS))
    args = ap.parse_args()

    corpus, queries, test = load_corpus(), load_queries(), load_qrels(args.split)
    qids = sorted(test, key=int)
    if args.split == "train":
        random.Random(0).shuffle(qids)
        qids = qids[:60]
    qids = qids[:args.limit]
    hybrid = hybrid_run(args.split, test)
    gold = gold_verdicts()
    configs = [(args.model, args.k)] if args.model else CONFIGS
    os.makedirs(OUT_DIR, exist_ok=True)

    final = args.split == "test" and not args.limit
    results_path = os.path.join(ROOT, "results", "generation.json" if final else f"generation_{args.split}.json")
    results = json.load(open(results_path)) if os.path.exists(results_path) and not args.limit else {}
    majority = Counter(gold[q] for q in qids).most_common(1)[0]
    print(f"{len(qids)} claims, gold: {dict(Counter(gold[q] for q in qids))}; "
          f"majority-class accuracy {majority[1] / len(qids):.3f}")

    gen = None
    for key, k in configs:
        if gen is None or gen.key != key:
            del gen
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            gen = Generator(key)
            print(f"\n{key}: {torch.cuda.memory_allocated() / 1e9:.2f} GB of weights on GPU")
        name = (f"{key}_k{k}" + (f"_{args.prompt}" if k else "") + f"_{args.split}"
                + (f"_first{args.limit}" if args.limit else ""))
        print(f"--- {name}")
        records = run_config(gen, k, qids, queries, corpus, hybrid, args.batch_size,
                             os.path.join(OUT_DIR, name + ".jsonl"), args.prompt)
        m = score(records, gold, test)
        m["peak_vram_gb"] = torch.cuda.max_memory_allocated() / 1e9
        results[name] = m
        print(f"accuracy {m['accuracy']:.3f} | macro-F1 {m['macro_f1']:.3f} | format ok {m['format_ok']:.3f} | "
              f"cited {m['answered_with_citation']} | invalid cites {m['invalid_citation_rate']:.3f} | "
              f"{m['seconds_per_claim']:.2f} s/claim | peak {m['peak_vram_gb']:.2f} GB")
        print("  per-class F1: " + ", ".join(f"{c} {v['f1']:.3f}" for c, v in m["per_class"].items()))
        print(f"  labelled claims: evidence in context {m['evidence_in_context']:.3f}; accuracy when in "
              f"context {m['accuracy_labelled_evidence_in_context']:.3f}, when missing "
              f"{m['accuracy_labelled_evidence_missing']:.3f}")
        if not args.limit:  # train-sample results go to generation_train.json, test to generation.json
            with open(results_path, "w") as f:
                json.dump(results, f, indent=2, default=float)


if __name__ == "__main__":
    main()
