"""
Faithfulness judge: is each sentence of the generated explanation actually
backed by the abstract it cites?

Natural language inference (NLI): given a PREMISE (evidence text) and a
HYPOTHESIS (a statement), a model trained on NLI data outputs probabilities for
    entailment    the premise implies the hypothesis
    neutral       the premise doesn't say
    contradiction the premise rules it out

    premise   = cited abstract (or a window of 1-2 of its sentences)
    hypothesis = one explanation sentence, citation markers removed
    support score = max entailment probability over premise windows

Why windows: NLI models are trained on short premises (one or two sentences).
On a whole 300-token abstract the decisive sentence gets diluted, so we take the
best of {whole abstract, every single sentence, every pair of adjacent sentences}.
This is the sentence-level idea behind SummaC (Laban et al., 2022).
"""
import re

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

NLI_MODEL = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"


def split_sentences(text):
    """Regex splitter; reproduces SciFact's own sentence indices on the abstracts checked."""
    return [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])", text.strip()) if s.strip()]


def strip_citations(sentence):
    return re.sub(r"\s*\[\d+(?:\s*[,;]\s*\d+)*\]", "", sentence).strip()


LEAD_IN = re.compile(r"^(?:however,\s*)?(?:the\s+)?abstracts?\s*(?:\d+\s*)?(?:also\s+)?(?:states?|reports?|shows?|"
                     r"indicates?|finds?|found|demonstrates?|describes?|notes?|mentions?)\s+that\s+", re.I)
META_TAIL = re.compile(r",?\s*(?:which|and this|this|thus|therefore|so|indicating that this|suggesting that this)\b"
                       r"[^.]*\bclaim\b.*$", re.I)


def factual_part(sentence):
    """The checkable statement inside an explanation sentence, or None for verdict-only sentences.

    "Abstract [2] states that X, which directly supports the claim."  ->  "X"
    "This directly supports the claim that X."                        ->  None (about the verdict)
    NLI can only check statements about the evidence; "the claim is supported" isn't one,
    because the abstract never mentions the claim. The verdict itself is scored separately.
    """
    s = strip_citations(sentence)
    s = META_TAIL.sub("", s).strip().rstrip(".,;")
    s = LEAD_IN.sub("", s).strip()
    if re.search(r"\bclaims?\b", s, re.I) or len(s.split()) < 4:
        return None
    return s[0].upper() + s[1:] + "."


def windows(abstract):
    sents = split_sentences(abstract)
    return [abstract] + sents + [f"{a} {b}" for a, b in zip(sents, sents[1:])]


class NLIJudge:
    def __init__(self, device="cuda", batch_size=32):
        self.device, self.batch_size = device, batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(NLI_MODEL)
        # fp32: DeBERTa-v3 can overflow in fp16, and the model (435M) is small enough.
        self.model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL).to(device).eval()
        self.label_ids = {v.lower(): k for k, v in self.model.config.id2label.items()}
        self.ent, self.con = self.label_ids["entailment"], self.label_ids["contradiction"]

    @torch.no_grad()
    def probs(self, premises, hypotheses):
        """-> array (n, 3) of [entailment, neutral, contradiction]-ordered-as-model probabilities."""
        order = np.argsort([len(p) for p in premises])
        out = np.zeros((len(premises), self.model.config.num_labels), dtype=np.float32)
        for i in range(0, len(order), self.batch_size):
            idx = order[i:i + self.batch_size]
            enc = self.tokenizer([premises[j] for j in idx], [hypotheses[j] for j in idx],
                                 truncation="only_first", max_length=512, padding=True,
                                 return_tensors="pt").to(self.device)
            out[idx] = torch.softmax(self.model(**enc).logits.float(), -1).cpu().numpy()
        return out

    def support_scores(self, items):
        """items: list of (hypothesis, [abstract texts]) -> max entailment prob per item."""
        premises, hyps, owner = [], [], []
        for i, (hyp, abstracts) in enumerate(items):
            for a in abstracts:
                for w in windows(a):
                    premises.append(w)
                    hyps.append(hyp)
                    owner.append(i)
        ent = self.probs(premises, hyps)[:, self.ent]
        scores = np.zeros(len(items))
        np.maximum.at(scores, np.array(owner), ent)
        return scores
