"""
Cross-encoder reranking.

A bi-encoder (dense.py) embeds the query and the document separately and
compares two vectors. A cross-encoder reads them together as one input:

    [CLS] claim [SEP] abstract [SEP] -> transformer -> one relevance score

so every claim word can attend to every abstract word ("does THIS abstract
contradict THIS specific number?"). Much more accurate, but nothing can be
precomputed: it must run once per (query, doc) pair. So it only rescores the
top candidates from the fast retrievers.
"""
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

RERANKERS = {
    # Trained on MS MARCO web-search queries; small and fast.
    "minilm-ce": "cross-encoder/ms-marco-MiniLM-L-6-v2",
    # Trained on a broad mix of retrieval datasets; 12x larger.
    "bge-reranker-base": "BAAI/bge-reranker-base",
}


class CrossEncoderReranker:
    def __init__(self, key, device="cuda", batch_size=32, max_len=512):
        self.key = key
        self.device, self.batch_size, self.max_len = device, batch_size, max_len
        self.tokenizer = AutoTokenizer.from_pretrained(RERANKERS[key])
        dtype = torch.float16 if device == "cuda" else torch.float32
        self.model = AutoModelForSequenceClassification.from_pretrained(
            RERANKERS[key], dtype=dtype).to(device).eval()

    @property
    def n_params(self):
        return sum(p.numel() for p in self.model.parameters())

    @torch.no_grad()
    def score(self, query, docs):
        """Relevance score (a logit: higher = more relevant) for each doc text."""
        order = np.argsort([len(d) for d in docs])  # similar lengths per batch = less padding
        scores = np.zeros(len(docs), dtype=np.float32)
        for i in range(0, len(docs), self.batch_size):
            idx = order[i:i + self.batch_size]
            # Passing two texts makes the tokenizer build "[CLS] query [SEP] doc [SEP]".
            # truncation="only_second" cuts the abstract, never the claim.
            enc = self.tokenizer([query] * len(idx), [docs[j] for j in idx], padding=True,
                                 truncation="only_second", max_length=self.max_len,
                                 return_tensors="pt").to(self.device)
            scores[idx] = self.model(**enc).logits[:, 0].float().cpu().numpy()
        return scores
