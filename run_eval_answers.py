"""
Step 8: evaluate the generated answers beyond "is the verdict right?".

A. Validate the judge. Before trusting an NLI model to grade explanations, check it
   on SciFact's gold rationales (train claims): does it say ENTAILMENT for
   (rationale -> SUPPORT claim), CONTRADICTION for (rationale -> CONTRADICT claim),
   and NOT entailment for (non-rationale sentence of the same abstract -> claim)?
B. Citation accuracy vs. gold evidence documents (labelled claims answered
   SUPPORT/CONTRADICT, gold evidence in the prompt): precision and recall.
C. Faithfulness: every explanation sentence of a SUPPORT/CONTRADICT answer is
   scored against the abstract(s) that sentence cites. NOT ENOUGH INFO answers are
   excluded: "no abstract mentions X" is a statement about absence, which NLI
   can't check.
D. Does unfaithfulness predict a wrong verdict? AUROC of the answer's weakest
   sentence score, and a gate: answers whose weakest sentence scores below tau
   become NOT ENOUGH INFO. tau is tuned on the 60 train-sample answers only.
"""
import json
import os
import random
import re

import numpy as np

from data import load_corpus, load_queries
from faithfulness import NLIJudge, factual_part, split_sentences
from run_generate import OUT_DIR, gold_verdicts
from run_rerank import CACHE_DIR, ROOT

CONFIGS = ["qwen3-4b-nf4_k3_v2_test", "qwen3-4b-nf4_k5_v2_test", "qwen3-1.7b_k3_v2_test"]
TRAIN = "qwen3-4b-nf4_k3_v2_train"
TAUS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def gold_evidence():
    """query_id -> {doc_id: (label, [rationale sentence indices])}."""
    with open(os.path.join(ROOT, "data", "scifact", "queries.jsonl"), encoding="utf-8") as f:
        return {q["_id"]: {d: (ev[0]["label"], sorted({s for e in ev for s in e["sentences"]}))
                           for d, ev in q["metadata"].items()}
                for q in map(json.loads, f)}


def load(name):
    with open(os.path.join(OUT_DIR, name + ".jsonl"), encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def auroc(scores, labels):
    """P(score of a random positive > score of a random negative), ties count half."""
    s, y = np.asarray(scores), np.asarray(labels, bool)
    pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum())
                 / (len(pos) * len(neg)))


def validate_judge(judge, corpus, queries, evidence, n_per_group=300):
    rng = random.Random(0)
    groups = {"SUPPORT rationale": [], "CONTRADICT rationale": [], "non-rationale sentence": []}
    with open(os.path.join(ROOT, "data", "scifact", "qrels", "train.tsv")) as f:
        train_ids = sorted({l.split("\t")[0] for l in f.read().splitlines()[1:]}, key=int)
    skipped = 0
    for q in train_ids:
        for d, (label, idx) in evidence.get(q, {}).items():
            sents = split_sentences(corpus[d]["text"])
            if not idx or max(idx) >= len(sents):
                skipped += 1  # our sentence split disagrees with SciFact's here
                continue
            groups[f"{label} rationale"].append((" ".join(sents[i] for i in idx), queries[q]))
            others = [s for i, s in enumerate(sents) if i not in idx]
            if others:
                groups["non-rationale sentence"].append((rng.choice(others), queries[q]))
    print(f"--- A. judge validation on train rationales ({skipped} rationales skipped: split mismatch)")
    print(f"{'pair (premise -> claim)':26s} {'n':>4s} {'entail':>7s} {'neutral':>8s} {'contra':>7s}")
    result = {}
    for name, pairs in groups.items():
        pairs = rng.sample(pairs, min(n_per_group, len(pairs)))
        p = judge.probs([a for a, _ in pairs], [b for _, b in pairs])
        pred = p.argmax(1)
        share = {lab: float(np.mean(pred == judge.label_ids[lab]))
                 for lab in ("entailment", "neutral", "contradiction")}
        result[name] = dict(n=len(pairs), **share)
        print(f"{name:26s} {len(pairs):4d} {share['entailment']:7.3f} {share['neutral']:8.3f} "
              f"{share['contradiction']:7.3f}")
    return result


def sentence_items(rec, corpus):
    """Split an explanation into checkable (statement, cited abstracts) items.

    Returns (items, n_meta): sentences that only talk about the verdict ("Therefore, the claim
    is contradicted.") are counted in n_meta and not judged (see faithfulness.factual_part)."""
    items, n_meta = [], 0
    ctx = rec["context"]
    for s in split_sentences(rec["explanation"]):
        nums = [int(n) for g in re.findall(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]", s) for n in re.split(r"[,;]", g)]
        docs = [ctx[n - 1] for n in nums if 1 <= n <= len(ctx)]
        if not docs:  # uncited sentence: judge against everything the answer cited, else the whole context
            docs = rec["cited"] or ctx
        hyp = factual_part(s)
        if hyp is None:
            n_meta += 1
            continue
        items.append((hyp, [corpus[d]["text"] for d in dict.fromkeys(docs)], bool(nums)))
    return items, n_meta


def faithfulness_scores(judge, name, records, corpus):
    """query_id -> {"scores": per-statement support scores, "meta": n verdict-only sentences}
    for SUPPORT/CONTRADICT answers. Cached in cache/faith2_<name>.json."""
    path = os.path.join(CACHE_DIR, f"faith2_{name}.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    flat, owner, out = [], [], {}
    for r in records:
        if r["verdict"] in ("SUPPORT", "CONTRADICT"):
            items, n_meta = sentence_items(r, corpus)
            out[r["query_id"]] = {"scores": [], "meta": n_meta, "statements": [h for h, _, _ in items]}
            for hyp, abstracts, _ in items:
                flat.append((hyp, abstracts))
                owner.append(r["query_id"])
    for q, s in zip(owner, judge.support_scores(flat).tolist()):
        out[q]["scores"].append(s)
    with open(path, "w") as f:
        json.dump(out, f)
    return out


def weakest(entry):
    # An answer that states no checkable evidence at all gets 0: nothing backs its verdict.
    return min(entry["scores"]) if entry["scores"] else 0.0


def citation_metrics(records, evidence):
    prec, rec_, any_gold = [], [], []
    for r in records:
        gold = set(evidence.get(r["query_id"], {}))
        in_ctx = gold & set(r["context"])
        if r["verdict"] not in ("SUPPORT", "CONTRADICT") or not in_ctx or not r["cited"]:
            continue
        hit = set(r["cited"]) & gold
        prec.append(len(hit) / len(r["cited"]))
        rec_.append(len(hit & in_ctx) / len(in_ctx))
        any_gold.append(bool(hit))
    return dict(n=len(prec), precision=float(np.mean(prec)), recall=float(np.mean(rec_)),
                cites_a_gold_doc=float(np.mean(any_gold)))


def gate(records, faith, tau):
    """Verdicts after turning SUPPORT/CONTRADICT answers with an unsupported sentence into NEI."""
    out = {}
    for r in records:
        v = r["verdict"]
        s = faith.get(r["query_id"])
        if v in ("SUPPORT", "CONTRADICT") and s is not None and weakest(s) < tau:
            v = "NOT ENOUGH INFO"
        out[r["query_id"]] = v
    return out


def sign_flip(a, b, n=10000, seed=0):
    d = np.asarray(b, float) - np.asarray(a, float)
    flips = np.random.default_rng(seed).choice([-1, 1], size=(n, len(d)))
    return d.mean(), (np.sum(np.abs((flips * d).mean(1)) >= abs(d.mean())) + 1) / (n + 1)


def main():
    corpus, queries = load_corpus(), load_queries()
    gold, evidence = gold_verdicts(), gold_evidence()
    judge = NLIJudge()
    results = {"judge_validation": validate_judge(judge, corpus, queries, evidence)}

    print("\n--- B/C/D. citations and faithfulness (SUPPORT/CONTRADICT answers)")
    all_faith = {}
    for name in CONFIGS + [TRAIN]:
        records = load(name)
        faith = faithfulness_scores(judge, name, records, corpus)
        all_faith[name] = faith
        cite = citation_metrics(records, evidence)
        answered = [r for r in records if r["query_id"] in faith]
        sent = [s for r in answered for s in faith[r["query_id"]]["scores"]]
        n_meta = sum(faith[r["query_id"]]["meta"] for r in answered)
        no_statement = sum(not faith[r["query_id"]]["scores"] for r in answered)
        weak = [weakest(faith[r["query_id"]]) for r in answered]
        correct = [r["verdict"] == gold[r["query_id"]] for r in answered]
        fully = [w >= 0.5 for w in weak]
        m = dict(citations=cite, answers=len(answered), statements=len(sent), verdict_only_sentences=n_meta,
                 answers_without_statement=no_statement,
                 statement_supported=float(np.mean([s >= 0.5 for s in sent])),
                 answer_fully_supported=float(np.mean(fully)),
                 fully_supported_if_correct=float(np.mean([f for f, c in zip(fully, correct) if c])),
                 fully_supported_if_wrong=float(np.mean([f for f, c in zip(fully, correct) if not c])),
                 auroc_weakest_statement_vs_correct=auroc(weak, correct))
        results[name] = m
        print(f"\n{name}: {len(answered)} SUPPORT/CONTRADICT answers, {len(sent)} checkable statements, "
              f"{n_meta} verdict-only sentences skipped, {no_statement} answers with no checkable statement")
        print(f"  citations (n={cite['n']}): precision {cite['precision']:.3f} | recall {cite['recall']:.3f} | "
              f"cites a gold doc {cite['cites_a_gold_doc']:.3f}")
        print(f"  statements supported {m['statement_supported']:.3f} | answers fully supported "
              f"{m['answer_fully_supported']:.3f} (correct verdict {m['fully_supported_if_correct']:.3f}, "
              f"wrong verdict {m['fully_supported_if_wrong']:.3f}) | AUROC {m['auroc_weakest_statement_vs_correct']:.3f}")

    print(f"\n--- D. faithfulness gate: tune tau on {TRAIN} (60 claims), apply to test")
    train = load(TRAIN)
    accs = []
    for tau in TAUS:
        g = gate(train, all_faith[TRAIN], tau)
        accs.append(np.mean([g[r["query_id"]] == gold[r["query_id"]] for r in train]))
    print("  train accuracy by tau: " + ", ".join(f"{t}: {a:.3f}" for t, a in zip(TAUS, accs)))
    best = TAUS[int(np.argmax(accs))]  # first (smallest) tau among ties: the least intrusive gate
    print(f"  chosen tau = {best}")
    results["gate"] = dict(tau=best, train_accuracy=dict(zip(map(str, TAUS), map(float, accs))))
    for name in CONFIGS:
        records = load(name)
        g = gate(records, all_faith[name], best)
        before = [r["verdict"] == gold[r["query_id"]] for r in records]
        after = [g[r["query_id"]] == gold[r["query_id"]] for r in records]
        diff, p = sign_flip(before, after)
        changed = sum(g[r["query_id"]] != r["verdict"] for r in records)
        results["gate"][name] = dict(before=float(np.mean(before)), after=float(np.mean(after)),
                                     changed=changed, p=float(p))
        print(f"  {name}: accuracy {np.mean(before):.3f} -> {np.mean(after):.3f} ({diff:+.3f}, p={p:.4f}), "
              f"{changed} verdicts changed to NEI")

    with open(os.path.join(ROOT, "results", "answer_eval.json"), "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
