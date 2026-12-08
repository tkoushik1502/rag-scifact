# Manual audit of the NLI faithfulness judge

Model answers: `qwen3-4b-nf4_k3_v2_test` (4B NF4, top-3 abstracts). Statements are the factual
parts of explanation sentences (`faithfulness.factual_part`), judged against the abstract(s)
they cite. Random samples (seed 2) of 15 statements the judge scored < 0.5 ("unsupported") and
8 it scored ≥ 0.5 ("supported"); each was read against the full cited abstract.

## Audit 1 (before extracting factual parts)

12 sentences flagged unsupported (seed 1): 11 were verdict-only sentences
("This directly supports the claim that …", "Therefore, the claim is contradicted by the evidence.").
NLI can't confirm these because the abstract never mentions the claim. 1 was a genuine
over-inference ("…implying that proteins synthesized at the growth cone are ubiquitinated at a
higher rate…"). This led to `factual_part`, which removes verdict talk before judging.

## Audit 2 (factual statements)

| # | Judge score | Statement (shortened) | Manual label | Why |
|---|---|---|---|---|
| F0 | 0.30 | Granuloma centres are pro-inflammatory (AMPs, ROS, eicosanoids), indicating a pro-inflammatory response | supported | near-verbatim + trivial inference |
| F1 | 0.00 | IF3 and tRNA change conformation…, implying a role for IF3 in distinguishing initiator tRNA | borderline | first half verbatim; second half inferred from "IFs enable the selection of initiator tRNA" |
| F2 | 0.41 | HPV testing detected more CIN2+ than cytology at round 1 (RR 1.25, p = 0.015) | not verifiable | the figure is past the 1,600-character display cut |
| F3 | 0.01 | The genome of Commelina yellow mottle virus is 7489 bp | supported | verbatim; abstract has a typo ("mellow") |
| F4 | 0.08 | No significant gene-environment interactions; environment doesn't modify genetic risks | supported | paraphrase of "none of the 120 comparisons…" |
| F5 | 0.15 | EBI2 guides B cells to follicular niches; 7α,25-OHC is its ligand and guides migration | supported | combines two cited abstracts; the judge checks each alone |
| F6 | 0.07 | The degeneration is shown as a harmful effect, not delayed | supported | abstract reports GABAergic neuron degeneration |
| F7 | 0.00 | This confirms that glycolysis is a primary glycometabolic pathway in cells… | **unsupported** | neither abstract says this |
| F8 | 0.07 | Long-term psychological benefits, sustained improvements in mental health | supported | "improvements were largely maintained" up to 4 years |
| F9 | 0.01 | Ligands engage distinct regions of GLP-1R…, implying distinct signalling profiles | supported | that is what biased agonism means |
| F10 | 0.25 | ApoE4 increases Aβ production in human neurons | supported | verbatim |
| F11 | 0.47 | Chicken MDA5 senses IBDV; knockdown reduces antiviral responses | supported | abstract reports both |
| F12 | 0.24 | Subcutaneous WAT browns with cold; genes incl. neuregulin 4 upregulation | supported | abstract reports both |
| F13 | 0.10 | ApoE4 increases tau phosphorylation and causes GABAergic degeneration | supported | verbatim |
| F14 | 0.00 | Cold induces browning through de novo differentiation of beige adipocytes | supported | verbatim |
| P0–P7 | 0.98–1.00 | 8 statements scored supported | supported (8/8) | all near-verbatim or close paraphrase |

**Flagged statements:** 12 of the 14 verifiable ones are false alarms, 1 is unsupported and 1 is borderline.
**Passed statements:** 8 of 8 are correct.

Implication: the judge's "supported" can be trusted. Its "unsupported" usually means paraphrase, a
multi-abstract statement, or a typo, rather than a hallucination. Correcting the judge's 0.811
supported rate with the audit's false-alarm rate (12–13 of 14) gives an estimated **~97–99%** of
factual statements actually supported. This estimate rests on small samples (15 + 8).
