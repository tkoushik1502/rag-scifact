"""
Compare generation configs on the test claims, claim by claim.

- Paired significance: per-claim correctness (0/1) of config A vs. B, sign-flip
  permutation test on the differences (same idea as evaluate.paired_permutation_test).
- Confusion matrix per config.
- Where retrieval helps / hurts vs. closed-book: example claims.
"""
import json
import os

import numpy as np

from run_generate import OUT_DIR, gold_verdicts

BASE = "qwen3-4b-nf4_k3_v2_test"
OTHERS = ["qwen3-4b-nf4_k0_test", "qwen3-1.7b_k3_v2_test", "qwen3-4b-nf4_k5_v2_test"]
SHORT = {"SUPPORT": "SUP", "CONTRADICT": "CON", "NOT ENOUGH INFO": "NEI", None: "???"}


def load(name):
    path = os.path.join(OUT_DIR, name + ".jsonl")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return {r["query_id"]: r for r in map(json.loads, f)}


def correct(run, gold):
    return {q: float(r["verdict"] == gold[q]) for q, r in run.items()}


def sign_flip_test(a, b, n=10000, seed=0):
    d = np.array([b[q] - a[q] for q in a])
    rng = np.random.default_rng(seed)
    flips = rng.choice([-1, 1], size=(n, len(d)))
    null = np.abs((flips * d).mean(1))
    return d.mean(), (np.sum(null >= abs(d.mean())) + 1) / (n + 1)


def confusion(run, gold):
    labels = ["SUPPORT", "CONTRADICT", "NOT ENOUGH INFO"]
    print("        pred: " + " ".join(f"{SHORT[p]:>4s}" for p in labels + [None]))
    for g in labels:
        row = [sum(1 for q, r in run.items() if gold[q] == g and r["verdict"] == p) for p in labels + [None]]
        print(f"  gold {SHORT[g]}:   " + " ".join(f"{n:4d}" for n in row))


def main():
    gold = gold_verdicts()
    base = load(BASE)
    cb = correct(base, gold)
    print(f"{BASE}: accuracy {np.mean(list(cb.values())):.3f}")
    confusion(base, gold)
    for name in OTHERS:
        run = load(name)
        if run is None or len(run) < len(base):
            print(f"\n{name}: not finished")
            continue
        c = correct(run, gold)
        diff, p = sign_flip_test(cb, c)
        print(f"\n{name}: accuracy {np.mean(list(c.values())):.3f}  ({diff:+.3f} vs {BASE}, p={p:.4f})")
        confusion(run, gold)
        if name.endswith("k0_test"):
            fixed = [q for q in base if cb[q] and not c[q]]
            broken = [q for q in base if c[q] and not cb[q]]
            print(f"  retrieval fixes {len(fixed)} claims, breaks {len(broken)}")
            from data import load_queries
            queries = load_queries()
            for label, qs in (("fixed by retrieval", fixed[:2]), ("broken by retrieval", broken[:2])):
                for q in qs:
                    print(f"  [{label}] gold {SHORT[gold[q]]} | closed-book {SHORT[run[q]['verdict']]} | "
                          f"RAG {SHORT[base[q]['verdict']]}: {queries[q]}")
                    print(f"      RAG: {base[q]['explanation'][:220]}")


if __name__ == "__main__":
    main()
