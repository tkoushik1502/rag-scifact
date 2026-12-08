# How this project works, step by step

A study guide to the code in this repo. For each step: **what** we built, **how** it works, **why not** the obvious alternatives, and **why this** choice. Numbers come from [README.md](README.md).

**The big picture.** RAG (retrieval-augmented generation) = *find the relevant documents first, then let a language model answer using only them*. A model answering from memory can't cite anything and makes things up. A model reading the right abstracts can quote them. So the system has two halves, and each is measured separately:

1. **Retrieval** (steps 1–6): out of 5,183 abstracts, put the right ones in the top 3.
2. **Generation** (steps 7–9): read those 3, decide SUPPORT / CONTRADICT / NOT ENOUGH INFO, and cite the evidence.

---

## Step 1: Load and explore the corpus

**What.** SciFact in BEIR format: 5,183 abstracts, 809 train claims, 300 test claims, and expert labels saying which abstract is relevant to each claim.

**How.** `data.py` loads three files: the corpus, the claims, and the relevance labels ("qrels").

**Why SciFact?** The labels were made by experts, claims can be supported *or contradicted* (harder than plain question answering), and it's a standard benchmark, so our numbers can be compared with published ones.

**Why this way of working.** All tuning happens on the train claims. Test numbers are reported once per method, so we never tune on the test set by accident.

## Step 2: BM25 keyword search, from scratch

**What.** The classic search-engine ranking function, implemented on an inverted index (word → list of documents containing it).

**How BM25 scores a document.** For each claim word that appears in it, the score combines three things:
- **idf:** how rare the word is across the corpus. "the" is worth ~0, "PrP" is worth a lot.
- **Term frequency, with saturation (k1):** the 5th occurrence of a word counts much less than the 1st.
- **Length normalisation (b):** long abstracts aren't rewarded just for containing more words.

**Stemming** merges *inhibits / inhibition / inhibited* into one term.

**What we found.**
- **Stemming matters:** +0.029 nDCG@10.
- **Stopword removal barely matters:** +0.001, because idf already gives common words almost no weight.
- **Tuning k1 and b gains only +0.003.** BM25's defaults are robust.

**Why not plain word overlap?** It treats "the" and "PrP" as equally important, and long documents win just by having more words.

**Why this.** BM25 is still the baseline every retrieval paper must beat. It needs no model, takes 0.1 ms per query, and scored 0.682 (published: ~0.665–0.68).

## Step 3: Retrieval evaluation

**What.** Metrics to compare rankings: nDCG@10, recall@k, MRR@10, plus a significance test.

**How.**
- **Recall@k:** is the right abstract anywhere in the top k?
- **MRR:** 1 / (rank of the first correct abstract).
- **nDCG@10:** gives credit for correct abstracts, discounted by rank (log scale), normalised so that 1.0 is a perfect ranking.
- **Paired permutation test:** for each claim, randomly swap which method got which score, 10,000 times. If the real difference is rarely beaten by these random swaps, it isn't luck. The test is *paired* because both methods answer the same claims.

**Why not just accuracy?** Retrieval returns a ranked list, and a correct abstract at rank 1 is worth more than one at rank 9.

**Why this.** These are BEIR's standard metrics, and the test tells real gains from noise, which mattered later: several "improvements" weren't real.

## Step 4: Dense retrieval (embeddings)

**What.** Encode every abstract once into a vector of 384–768 numbers, encode the claim the same way, and rank abstracts by cosine similarity. We compared 4 models.

**How.** A transformer reads the text, and the output vectors are pooled into one (the [CLS] token's vector, or the mean of all tokens). Models trained for retrieval (bge, e5) were trained so that a query and its relevant passage end up close together. The corpus embeddings are cached, so a query costs one encoder pass plus a matrix multiply.

**What we found.**
- **"Neural" doesn't automatically win.** General-purpose MiniLM (0.653) is *below* BM25. Retrieval-trained bge-base reaches 0.742.
- **Dense and BM25 fail on different claims:**
  - Dense wins on **paraphrase**: "silencing Bcl2" finds "BCL-2 is required" at rank 1, where BM25 had it at 75.
  - BM25 wins on **exact rare terms**: "CTCF anchor sites" is rank 1 for BM25 and rank 19 for dense.

**Why not only BM25?** It can't match meaning without shared words.

**Why not only dense?** It blurs rare identifiers into a 768-number summary.

**Why this.** Their errors are complementary, which sets up step 5.

## Step 5: Hybrid search (rank fusion)

**What.** Combine the BM25 and dense rankings with weighted Reciprocal Rank Fusion (RRF).

**How.** Each document's score = Σ weight / (k + rank) over the two lists. RRF uses only *ranks*, so it doesn't matter that BM25 scores (0–50) and cosine similarities (0–1) are on different scales. A small **k** trusts the top of each list more; the **weights** set how much each list counts. Both were tuned on train.

**What we found.**
- **Tuned fusion: 0.761, +0.019 over bge-base, p = 0.0007**, a real gain. Recall@100 reaches 0.974.
- **The popular default (k = 60, equal weights) is *worse* than dense alone (0.734).** It gives the weaker BM25 an equal vote. The tuned setting gives dense 70% of the weight.

**Why not score fusion?** It tied (0.761), but it needs score normalisation and full score vectors; RRF needs neither.

**Why this.** It's simple, needs no extra model, and is significantly better than either retriever alone.

## Step 6: Cross-encoder reranking (a negative result)

**What.** Re-score the top 100 with a cross-encoder: a model that reads the claim *and* the abstract together and outputs a relevance score. This usually beats embeddings.

**How.** In a bi-encoder (step 4), the claim and the abstract never "see" each other; they're compared only as vectors. In a cross-encoder, attention runs across both texts, so it can check details. It's slower, so it's used only on the top-N candidates.

**What we found: it hurt.**
- Reranking dropped nDCG@10 by 0.079 (MiniLM) and 0.046 (bge-reranker), both p < 0.001.
- **Why:** the damage was worst on CONTRADICT claims (−0.068) and on NOT ENOUGH INFO claims (−0.173). These rerankers were trained on "query + passage that answers it", so they learned *agreement*, not *topical relevance*.
- Rephrasing claims as questions didn't help, so the problem is what the models learned, not the input format.

**Why keep this step?** A negative result with a diagnosis is worth more than a silent omission. The lesson: a reranker encodes one particular definition of "relevant", so evaluate it on your task before adding it. The final pipeline has no reranker.

## Step 7: Answer generation with a local LLM

**What.** Qwen3-4B-Instruct, 4-bit, running on the laptop. It reads the claim plus the top-3 abstracts, numbered [1]–[3], and outputs `VERDICT: …` and `EXPLANATION: … [n]`.

**How.**
- **Numbered citations:** small models copy "[2]" reliably but garble 8-digit IDs, so the numbers are mapped back to corpus IDs afterwards.
- **Greedy decoding:** always take the top token, so every result is reproducible.
- **4-bit NF4 quantisation:** weights are stored in 4 bits using levels spaced for normally-distributed weights, and unpacked to bf16 for each matrix multiply. That's 2.7 GB instead of 8 GB.
- **Prompt chosen on a 60-claim *train* sample** (v1 0.733 → v2 0.767), then frozen before any test run.

**What we found.**
- **Retrieval is the whole game.** Closed-book, the model gets 0.420, no better than always saying SUPPORT (0.413). With 3 abstracts it gets **0.747**.
- **A bigger model in 4-bit beats a smaller one at full precision:** 4B NF4 0.747 vs. 1.7B bf16 0.590, with *less* memory. The 1.7B model caught only 5 of 64 contradictions.
- **More context is worse:** top-5 scores 0.717 (p = 0.034). The extra abstracts are distractors that push the model toward SUPPORT.

**Why not an API model (GPT-4, Claude)?** The goal was a system that runs privately on a laptop, and a smaller model makes the pipeline's own contribution visible.

**Why this.** It's the strongest model that fits in 6 GB, and every decision (k = 3, the prompt, the model) was made on train data or by significance tests.

## Step 8: Answer evaluation (faithfulness and citations)

**What.** We checked whether answers cite the right abstracts, and whether every statement is actually backed by the cited abstract.

**How.**
- **Citation precision and recall** against SciFact's gold evidence.
- **Faithfulness:** an NLI model (DeBERTa-v3-large) answers "does this abstract *entail* this sentence?" It's applied over the whole abstract, single sentences and sentence pairs, because NLI models were trained on short premises.
- **The judge was validated first** on known evidence: it's precise (2% false support) but strict (it confirms only half of true support).
- **The judge's flags were audited by hand.**

**What we found.**
- Citations are good: precision 0.904, recall 0.926.
- **The judge's first numbers were misleading.** 11 of 12 "unsupported" sentences were verdict talk ("this supports the claim"), which no abstract can entail. After extracting only the factual part and auditing by hand, the **true faithfulness is ~97–99%**.
- **The model doesn't invent facts; it over-concludes.** Wrong verdicts usually quote the abstract correctly, then claim more than it shows.
- So a "faithfulness gate" (reject answers with unsupported sentences) didn't help, and tuning on train correctly chose not to use one.

**Why not let the LLM grade itself?** It shares its own blind spots. A separate, validated, deterministic judge is more trustworthy.

**Why this.** "Accuracy" alone hides *how* a RAG system fails. Here the failure is reasoning, not retrieval or hallucination, which pointed straight to Project 3 (fine-tuning to fix the reasoning).

## Step 9: Demo app

**What.** A Gradio web app: type a claim, see the retrieved abstracts, the streamed verdict and the cited explanation.

**How.**
- `pipeline.py` runs exactly the evaluated configuration. We checked that it reproduces the evaluated top-3 on 299 of 300 test claims.
- Streaming uses `TextIteratorStreamer`, with generation running in a background thread.
- Example clicks use `run_on_click`, which fixes a race between filling the box and running the check.

**Why Gradio, not a React frontend?** It's a web UI for a Python function in ~100 lines, with streaming built in, and it runs on Hugging Face Spaces as-is.

**Why this.** A demo makes the system tangible. It uses only settings the evaluations justified, and its examples are random test claims, including two the model gets wrong.

---

## What to remember

1. Measure retrieval and generation separately. Most RAG quality comes from retrieval (0.420 → 0.747).
2. Popular defaults (RRF k = 60, off-the-shelf rerankers, top-5 context) can be worse than simpler choices. Test them on your task.
3. Validate your evaluator, then read its output. Our faithfulness judge needed two corrections.
4. Find *where* the system fails. Here it was conclusions, not facts, which set up the next project.
