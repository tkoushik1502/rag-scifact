"""
Dense retrieval: embed every document and query as a vector, then rank
documents by cosine similarity to the query vector.

    text -> transformer encoder -> one vector per token -> pool into one vector
         -> normalise to length 1 -> dot product with the query = cosine similarity

Embeddings are cached to cache/<model>.npy, since encoding the corpus is the
slow part and only has to happen once per model.
"""
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

CACHE_DIR = os.path.join(os.path.dirname(__file__), "cache")

# Each model was trained with its own pooling and its own text prefixes; using
# different ones at search time quietly costs accuracy.
MODELS = {
    "minilm": dict(name="sentence-transformers/all-MiniLM-L6-v2", pooling="mean",
                   q_prefix="", d_prefix=""),
    "bge-small": dict(name="BAAI/bge-small-en-v1.5", pooling="cls",
                      q_prefix="Represent this sentence for searching relevant passages: ", d_prefix=""),
    "bge-base": dict(name="BAAI/bge-base-en-v1.5", pooling="cls",
                     q_prefix="Represent this sentence for searching relevant passages: ", d_prefix=""),
    "e5-base": dict(name="intfloat/e5-base-v2", pooling="mean",
                    q_prefix="query: ", d_prefix="passage: "),
}


class DenseRetriever:
    def __init__(self, key, device="cuda", batch_size=32):
        self.key, self.spec = key, MODELS[key]
        self.device, self.batch_size = device, batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(self.spec["name"])
        # fp16 halves memory and doubles speed; embeddings don't need fp32 precision.
        dtype = torch.float16 if device == "cuda" else torch.float32
        self.model = AutoModel.from_pretrained(self.spec["name"], dtype=dtype).to(device).eval()
        self.max_len = min(512, self.tokenizer.model_max_length)

    @property
    def n_params(self):
        return sum(p.numel() for p in self.model.parameters())

    @torch.no_grad()
    def encode(self, texts, prefix=""):
        texts = [prefix + t for t in texts]
        # Batch texts of similar length together so batches carry little padding.
        order = np.argsort([len(t) for t in texts])
        out = np.zeros((len(texts), self.model.config.hidden_size), dtype=np.float32)
        for i in range(0, len(texts), self.batch_size):
            idx = order[i:i + self.batch_size]
            enc = self.tokenizer([texts[j] for j in idx], padding=True, truncation=True,
                                 max_length=self.max_len, return_tensors="pt").to(self.device)
            hidden = self.model(**enc).last_hidden_state  # (B, T, H): one vector per token
            if self.spec["pooling"] == "cls":
                vec = hidden[:, 0]  # the [CLS] token, trained to summarise the text
            else:
                mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                vec = (hidden * mask).sum(1) / mask.sum(1)  # average of real tokens, ignoring padding
            # Unit length, so dot product == cosine similarity (angle, not magnitude).
            out[idx] = F.normalize(vec.float(), dim=-1).cpu().numpy()
        return out

    def index(self, doc_ids, texts):
        self.doc_ids = list(doc_ids)
        path = os.path.join(CACHE_DIR, f"{self.key}.npy")
        if os.path.exists(path) and np.load(path, mmap_mode="r").shape[0] == len(texts):
            self.emb = np.load(path)
            self.index_seconds = None
        else:
            t0 = time.time()
            self.emb = self.encode(texts, self.spec["d_prefix"])
            self.index_seconds = time.time() - t0
            os.makedirs(CACHE_DIR, exist_ok=True)
            np.save(path, self.emb)
        self._emb_t = torch.from_numpy(self.emb).to(self.device)
        return self

    def search_batch(self, queries, k=100):
        """Exact nearest-neighbour search: one matrix multiply scores every doc for every query."""
        q = torch.from_numpy(self.encode(queries, self.spec["q_prefix"])).to(self.device)
        scores, top = torch.topk(q @ self._emb_t.T, k, dim=1)
        return [[(self.doc_ids[i], s) for i, s in zip(row_i, row_s)]
                for row_i, row_s in zip(top.tolist(), scores.tolist())]

    def search(self, query, k=10):
        return self.search_batch([query], k)[0]
