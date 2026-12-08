# RAG on SciFact

A retrieval-augmented generation system for scientific claim checking, built piece by piece and measured at every step. Given a claim like *"1 in 5 million in UK have abnormal PrP positivity"*, it finds the abstracts that support or contradict it, then a local open LLM writes a cited answer.

Dataset: [SciFact](https://github.com/allenai/scifact) in [BEIR](https://github.com/beir-cellar/beir) format: 5,183 abstracts, 809 train / 300 test claims with expert relevance labels. All tuning uses the train claims; test numbers are reported once per method.

## Roadmap

- [x] Step 1: Load and explore the corpus
- [x] Step 2: BM25 keyword retrieval from scratch
- [x] Step 3: Retrieval evaluation (nDCG, recall, MRR)
- [x] Step 4: Dense retrieval with an embedding model
- [x] Step 5: Hybrid search (BM25 + dense, reciprocal rank fusion)
- [x] Step 6: Cross-encoder reranking (negative result, analysed)
- [x] Step 7: Answer generation with a local LLM, with citations
- [x] Step 8: Answer evaluation (faithfulness, citation accuracy)
- [x] Step 9: Demo app

![Demo: the claim "Aspirin reduces the risk of colorectal cancer." gets a SUPPORT verdict citing two retrieved abstracts](docs/demo.jpg)

## Layout

```
data.py        loaders for corpus / claims / relevance labels; `python data.py` prints stats
bm25.py        BM25 on an inverted index: tokenise, stopwords, Snowball stemming, Lucene idf
evaluate.py    nDCG@k, recall@k, MRR@10, paired permutation significance test
run_bm25.py    text-processing ablation, k1/b grid search on train, test evaluation
dense.py       embedding retriever on plain `transformers`: CLS/mean pooling, model-specific
               prefixes, length-sorted batching, fp16, cached corpus embeddings
run_dense.py   compares 4 embedding models with BM25, per-claim win/loss analysis
hybrid.py      reciprocal rank fusion (weighted) and min-max score fusion
run_hybrid.py  tunes fusion on train, evaluates on test, significance vs. best single retriever
rerank.py      cross-encoder reranker ([CLS] claim [SEP] abstract -> relevance logit)
run_rerank.py  reranks the hybrid top-100 with 2 cross-encoders; tunes depth + blend on train
analyze_rerank.py  tests why reranking hurt: per claim type, claims rephrased as questions
generate.py    local LLM generator: prompts, numbered [1..k] citations, 4-bit NF4 loading, output parser
run_generate.py    verdict + cited explanation for every claim; resumable; scores verdicts vs. gold
analyze_generation.py  paired significance between configs, confusion matrices, examples
bench_generate.py  clean latency / memory measurement (batch 1, idle GPU)
faithfulness.py    NLI judge (DeBERTa-v3-large): checks each explanation statement against its cited abstract
run_eval_answers.py  judge validation, citation precision/recall, faithfulness, faithfulness gate
pipeline.py    the final pipeline for one live claim (hybrid retrieval -> top-3 -> Qwen3-4B), streamed
app.py         Gradio demo: verdict, cited explanation, retrieved abstracts with cited ones highlighted
results/       metrics JSON per method; runs/ holds top-100 rankings, generations/ every LLM answer
```

## Usage

```bash
pip install -r requirements.txt
# download and unzip https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip into data/
python data.py
python run_bm25.py
python run_dense.py      # downloads 4 embedding models from Hugging Face on first run
python run_hybrid.py
python run_rerank.py     # scores are cached in cache/, so reruns are instant
python analyze_rerank.py
python run_generate.py --split train --prompt v1   # prompt development on a 60-claim train sample
python run_generate.py --batch_size 2              # all test configs (needs ~4.5 GB free VRAM)
python analyze_generation.py
python bench_generate.py
python run_eval_answers.py
python pipeline.py       # checks the live pipeline reproduces the evaluated rankings
python app.py            # demo at http://127.0.0.1:7860 (needs ~4.5 GB free VRAM)
```

## Results (test, 300 claims)

| Method | nDCG@10 | Recall@10 | Recall@100 | MRR@10 | Latency |
|---|---|---|---|---|---|
| BM25 (k1=0.9, b=0.4) | 0.682 | 0.805 | 0.922 | 0.649 | 0.1 ms/query |
| BM25 (k1=1.5, b=0.4, tuned on train) | 0.685 | 0.807 | 0.921 | 0.653 | 0.1 ms/query |
| all-MiniLM-L6-v2 (23M, dim 384) | 0.653 | 0.790 | 0.935 | — | 0.5 ms/query |
| bge-small-en-v1.5 (33M, dim 384) | 0.707 | 0.833 | 0.943 | — | 0.8 ms/query |
| e5-base-v2 (109M, dim 768) | 0.727 | 0.851 | **0.963** | — | 9.6 ms/query |
| **bge-base-en-v1.5 (109M, dim 768)** | **0.742** | **0.871** | 0.961 | — | 6.4 ms/query |

| RRF BM25 + bge-base (k=60, equal weights: the common default) | 0.734 | 0.863 | 0.964 | 0.700 | |
| **RRF BM25 + bge-base (k=5, dense weight 0.7, tuned on train)** | **0.761** | **0.890** | **0.974** | **0.726** | |
| Score fusion BM25 + bge-base (alpha=0.9, tuned on train) | 0.761 | 0.890 | 0.973 | 0.726 | |
| RRF bge-base + e5-base (two dense models) | 0.758 | 0.884 | 0.959 | 0.723 | |
| RRF BM25 + bge-base + e5-base | 0.757 | 0.878 | 0.969 | 0.726 | |
| Hybrid top-100 reranked by ms-marco-MiniLM-L-6 cross-encoder (23M) | 0.682 | 0.797 | — | 0.653 | +0.19 s/claim |
| Hybrid top-100 reranked by bge-reranker-base (278M) | 0.715 | 0.840 | — | 0.683 | +0.63 s/claim |
| Hybrid + bge-reranker-base on top 5, 50/50 blend (tuned on train) | 0.762 | 0.890 | — | 0.729 | |

Dense latency includes encoding the query on the GPU; BM25 needs no model at all. Corpus encoding took 28 s (MiniLM) to ~6–10 min (base models, with the GPU shared with other apps).

Published BM25 baselines for SciFact are around 0.665–0.68 nDCG@10, so the from-scratch implementation is in line with standard toolkits.

BM25 findings (train claims):
- **Stemming matters, stopwords barely do.** Stemming adds +0.029 nDCG@10 by merging forms like *inhibits / inhibition / inhibited*; it shrinks the vocabulary from 35.5K to 26.1K terms. Stopword removal adds +0.001–0.002, because BM25's idf already gives near-zero weight to words that appear everywhere.
- **Tuning k1/b barely helps.** The whole 25-point grid spans 0.683–0.697 on train, and the tuned setting gains only +0.003 on test over the default. BM25's defaults are robust.
- **Recall@100 = 0.92** means BM25 already puts the right abstract somewhere in the top 100 for most claims. Ranking it into the top few is the harder problem, which motivates reranking.

Dense retrieval findings:
- **"Neural" doesn't automatically beat BM25.** The popular general-purpose MiniLM scores 0.029 *below* BM25. Models trained specifically for retrieval (bge, e5) beat it by up to +0.060.
- **Dense and BM25 fail on different claims.** Per claim, bge-base wins 89, BM25 wins 42, 169 tie. Dense wins on paraphrase: *"Silencing of Bcl2 is important for … tumors"* finds *"Antiapoptotic BCL-2 is required for maintenance of a model leukemia"* at rank 1 (BM25: rank 75). BM25 wins on exact rare terms: for a claim about *"CTCF anchor sites"*, BM25 ranks the relevant paper 1st and bge-base 19th, since an exact match on a rare identifier is precisely what idf rewards and what a 768-number summary can blur. Complementary errors are the case for combining them (next step).

Hybrid search findings (significance: paired permutation test vs. bge-base alone, 10,000 shuffles):
- **Tuned fusion is a real gain: +0.019 nDCG@10, p = 0.0007**, and recall@100 rises to 0.974, so 97% of claims now have their evidence in the candidate pool for reranking.
- **The common default hurts.** RRF with k=60 and equal weights scores 0.734, *below* bge-base alone (-0.008, p = 0.49, i.e. no detectable difference either way). Equal weights give the much weaker BM25 the same vote as the dense model. The tuned setting gives dense 70% of the weight and uses k=5, which trusts each list's top ranks far more than k=60 does.
- **Rank fusion and score fusion tie** (0.761 both). RRF needs no score normalisation and no full score vectors, so it is the simpler choice.
- **Fusing two dense models also helps (+0.016, p = 0.016)**, almost as much as adding BM25. The expected story, that dense models make correlated errors and BM25 doesn't, is weaker than assumed: bge-base and BM25 both miss the top 10 on 26 claims, bge-base and e5-base on 28. Adding all three (untuned, equal weights) is not significantly better than bge-base alone (p = 0.15).
- **Weights were tuned on train only** and the k grid's best (k=5) sits in the interior after extending it down to k=1, so the optimum isn't an artefact of the grid's edge.

Reranking findings (a negative result):
- **Both off-the-shelf cross-encoders make the hybrid ranking worse.** Reranking the full top-100: MiniLM -0.079, bge-reranker-base -0.046 nDCG@10 (both p < 0.001). The best setting found on train (bge-reranker on the top 5 only, blended 50/50 with the hybrid order) ties the hybrid: +0.001, p = 0.88. The MiniLM result (0.682) is close to the ~0.69 the BEIR paper reports for BM25 + the same cross-encoder on SciFact, so this is consistent with published behaviour rather than a bug.
- **Contradicted claims suffer more than supported ones**, matching the hypothesis that rerankers trained on "query + passage that answers it" learn agreement more than topical relevance:

  | Claim type (test) | n | Hybrid | + MiniLM CE | + bge-reranker |
  |---|---|---|---|---|
  | SUPPORT | 124 | 0.903 | 0.892 (-0.011) | 0.877 (-0.025) |
  | CONTRADICT | 64 | 0.861 | 0.812 (-0.048) | 0.793 (-0.068) |
  | no evidence label | 112 | 0.548 | 0.375 (-0.173) | 0.492 (-0.056) |

  The largest loss is on the 112 claims whose relevant abstract carries no SUPPORT/CONTRADICT label. These are SciFact's NOT ENOUGH INFO claims (confirmed in step 7): the labelled document is the paper the claim was cited from, but its abstract doesn't settle the claim. A reranker judging direct relevance reasonably prefers other abstracts, which the labels count as wrong.
- **Rephrasing claims as questions doesn't help** ("Is it true that …?": +0.001, p = 0.86), so the issue is what the models learned, not the input format.
- Takeaway: a reranker is a model trained for a specific notion of relevance; it needs to be evaluated (and ideally fine-tuned) on the target task before it goes into the pipeline. Here the pipeline keeps the hybrid ranking without reranking.
- Latency measured on an idle GPU (fp16, 100 candidates, ~340–370 tokens each): 0.19 s/claim (MiniLM), 0.63 s/claim (bge-reranker). During the full run the GPU was shared with other apps and bge-reranker took ~10 s/claim, so timings from that run aren't reported.

## Answer generation (step 7)

The generator reads the claim plus the top-k abstracts from the hybrid retriever and answers in a fixed format:

```
VERDICT: CONTRADICT
EXPLANATION: The trial found no reduction in mortality with the treatment [2].
```

Abstracts are numbered [1]..[k] in the prompt and citations are mapped back to corpus ids afterwards (small models copy "[2]" reliably, 8-digit ids less so). Decoding is greedy, so every result is reproducible. Gold verdicts come from SciFact: 124 SUPPORT, 64 CONTRADICT, 112 NOT ENOUGH INFO.

Prompt development used a fixed 60-claim **train** sample only: v1 (plain instructions) 0.733 accuracy, v2 (defines what counts as support / contradiction / not enough info) 0.767; v2 was frozen before any test run.

| Config (test, 300 claims) | Accuracy | Macro-F1 | SUPPORT F1 | CONTRADICT F1 | NEI F1 | vs. 4B k=3 |
|---|---|---|---|---|---|---|
| Always predict SUPPORT (majority class) | 0.413 | — | | | | |
| Qwen3-4B (NF4), **no retrieval** (closed-book) | 0.420 | 0.418 | 0.513 | 0.388 | 0.353 | -0.327 (p = 0.0001) |
| **Qwen3-4B-Instruct-2507 (NF4 4-bit), top-3 abstracts** | **0.747** | **0.731** | **0.810** | **0.688** | **0.694** | — |
| Qwen3-4B (NF4), top-5 abstracts | 0.717 | 0.694 | 0.796 | 0.645 | 0.642 | -0.030 (p = 0.034) |
| Qwen3-1.7B (bf16, full precision), top-3 abstracts | 0.590 | 0.478 | 0.687 | 0.139 | 0.608 | -0.157 (p = 0.0001) |

Significance: paired sign-flip permutation test on per-claim correctness, 10,000 shuffles.

All configs with retrieval: 100% of outputs in the required format, 0 citations to abstracts that weren't in the prompt, and ≥99.6% of SUPPORT/CONTRADICT answers cite at least one abstract. Whether the cited abstract is the right one and actually says what the explanation claims is step 8.

| Generator (idle GPU, batch 1, ~1,380 prompt tokens) | Weights | Peak VRAM | Latency | Decode speed |
|---|---|---|---|---|
| Qwen3-1.7B bf16 | 3.44 GB | 4.28 GB | 6.6 s/claim | 17 tok/s |
| Qwen3-4B NF4 | 2.69 GB | 4.14 GB | 11.6 s/claim | 8.6 tok/s |

Findings:
- **Retrieval is what makes the system work.** Closed-book, the 4B model is no better than always guessing SUPPORT (0.420 vs 0.413). With 3 retrieved abstracts it reaches 0.747: retrieval fixes 116 claims and breaks 18.
- **A bigger model in 4-bit beats a smaller model at full precision**, at *lower* memory: 4B NF4 uses 2.69 GB of weights vs. 3.44 GB for 1.7B bf16 and is +0.157 more accurate. The gap is almost all on contradictions: the 1.7B model finds 5 of 64 (it calls 28 of them SUPPORT). Recognising "this abstract is on topic but disagrees" is the hard part of the task, and it's the same agreement bias the rerankers showed in step 6. The cost is speed: 4-bit weights are unpacked on every matmul, so the 4B model generates at half the speed.
- **More context is not better.** Top-5 puts the evidence in the prompt more often than top-3 (95.7% vs 92.6% of labelled claims), yet accuracy drops 0.030 (p = 0.034). The two extra abstracts are mostly related-but-irrelevant papers, and the model more often turns them into a SUPPORT verdict for claims that are actually NOT ENOUGH INFO (38 vs 31 such errors).
- **The main remaining error is over-claiming support**: 31 of 112 NOT ENOUGH INFO claims get SUPPORT. The explanations show the model reasoning past what the abstract states, e.g. *"Since calcium influx is crucial for T cell activation…"* for a claim the abstract only touches on. Measuring this (is every sentence of the explanation backed by the cited abstract?) is step 8.
- **Retrieval misses cost less than expected.** When the gold abstract is in the top 3, accuracy on labelled claims is 0.839; when it's missing, 0.786 (n = 14), because other retrieved abstracts often carry the same finding.
- Timings from the evaluation runs aren't reported: the GPU was shared with another app that kept a 4B model loaded, and once VRAM filled, Windows silently moved memory to system RAM and generation slowed ~5x. `bench_generate.py` re-measures on an idle GPU.

## Answer evaluation (step 8)

A correct verdict isn't enough: the explanation must cite the right abstracts and say only what they say. Two checks, on every SUPPORT/CONTRADICT answer (NOT ENOUGH INFO answers state an absence, which can't be checked against a text):

1. **Citation accuracy** vs. SciFact's gold evidence documents, for labelled claims whose evidence was in the prompt.
2. **Faithfulness** with an NLI judge ([DeBERTa-v3-large](https://huggingface.co/MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli), trained on MNLI/FEVER/ANLI/LingNLI/WANLI). Each statement is the hypothesis, the cited abstract is the premise, and the score is the best entailment probability over the whole abstract, each sentence and each adjacent sentence pair (NLI models are trained on short premises). A statement scoring ≥ 0.5 counts as supported. A separate model is used rather than the generator grading itself, which would share its blind spots, and it is deterministic and fast (all configs score in a few minutes on the GPU).

**Validating the judge first** (train claims, SciFact gold rationale sentences as premise, claim as hypothesis):

| Premise → claim | n | entailment | neutral | contradiction |
|---|---|---|---|---|
| SUPPORT rationale | 300 | 0.487 | 0.480 | 0.033 |
| CONTRADICT rationale | 193 | 0.036 | 0.212 | 0.751 |
| random non-rationale sentence | 300 | 0.020 | 0.870 | 0.110 |

The judge is **precise but strict**: it almost never calls an irrelevant sentence entailing (2%) but confirms only half of the true support, since SciFact claims often generalise their rationale.

**Results (test):**

| Generator | Citation precision | Citation recall | Cites a gold doc | Statements supported (judge) | Verdict-only sentences | Answers stating no evidence |
|---|---|---|---|---|---|---|
| 4B NF4, top-3 | **0.904** | 0.926 | 0.938 | **0.811** | 214 of 426 | 49 of 219 (22%) |
| 4B NF4, top-5 | 0.875 | 0.929 | 0.940 | 0.787 | 235 of 488 | 45 of 225 (20%) |
| 1.7B bf16, top-3 | 0.612 | **0.989** | 0.992 | 0.775 | 421 of 625 | 50 of 175 (29%) |

Findings:
- **Measuring faithfulness needed two corrections, both found by reading the judge's output** ([audit](results/faithfulness_audit.md)). First pass: 11 of 12 sentences flagged unsupported were *verdict talk* ("This directly supports the claim that …"), which an abstract can't entail because it never mentions the claim. So the factual part is extracted first (`faithfulness.factual_part`: strip "Abstract [2] states that", cut "…, which supports the claim", skip verdict-only sentences). Second pass: of 14 verifiable statements still flagged, 12 were actually supported (paraphrase, a typo in the abstract, facts combined from two abstracts), 1 was unsupported and 1 borderline; 8 of 8 passed statements were correct. Correcting the judge's 0.811 with that false-alarm rate puts the **true faithfulness of the 4B model's factual statements at ~97–99%** (small audit sample, 15 + 8).
- **The model doesn't invent evidence; its errors are in the conclusion.** Fully-supported explanations are about as common for wrong verdicts as for right ones (0.565 vs 0.643), and the weakest-statement score barely predicts correctness (AUROC 0.57). The typical NOT ENOUGH INFO → SUPPORT error quotes the abstract correctly, then concludes more than it shows.
- **A faithfulness gate doesn't help.** Turning answers with an unsupported statement into NOT ENOUGH INFO lowers train accuracy at every threshold (0.767 → 0.60–0.65), so tuning on train picks no gate (τ = 0) and the test results are unchanged. It follows from the two points above: the gate mostly fires on the judge's false alarms, and wrong verdicts usually have faithful statements anyway.
- **Many explanations state no evidence at all** (22% for the 4B model): they restate the claim and give the verdict. The verdict may still be right, but a reader can't check it, which is worth fixing in the prompt ("quote the finding") before a demo.
- **The 1.7B model over-cites.** Recall 0.989 but precision 0.612: it cites nearly every abstract in the prompt, so its citations carry little information. The 4B model cites selectively (precision 0.904) and still finds 93% of the gold evidence.
- **Top-5 context lowers citation precision** (0.904 → 0.875) and statement support, in line with its lower verdict accuracy in step 7: the extra abstracts are mostly distractors.

## Demo (step 9)

`python app.py` starts a Gradio app on the final pipeline, using only settings chosen by the evaluations above: BM25 + bge-base fused by tuned RRF, no reranker (step 6), top-3 abstracts (step 7), Qwen3-4B-Instruct in 4-bit with prompt v2. The verdict appears as soon as the model writes it, and the explanation streams token by token. Cited abstracts are opened and tagged. Answers that give a SUPPORT/CONTRADICT verdict without citing anything get a caution note (step 8 found 22% state no evidence).

- **Same pipeline as evaluated.** `python pipeline.py` re-runs live retrieval on all 300 test claims: the top-3 matches the evaluated rankings on 299. The exception is a swap of dense ranks 2 and 3 on one claim, from fp16 rounding (queries were batched during evaluation, encoded one at a time live).
- **Latency on the laptop GPU:** retrieval 0.04–0.5 s, generation ~10–14 s; models load in ~25 s at startup.
- **Examples were picked at random from the test set** (one or two per gold label) and the model gets two of the five wrong, which the UI says. The aPKCζ example shows the step 8 failure mode live: the model correctly reports that *loss* of PKCζ enhances tumorigenesis, then concludes the opposite of what that means for the claim.
- The demo allows 256 new tokens instead of the evaluation's 128, because some explanations run past 2 sentences and a cut-off sentence looks broken. The verdict is always on the first line, so the evaluation was never cut before its verdict.
