"""
BM25 keyword retrieval, written from scratch on an inverted index.

score(q, d) = sum over query terms t of
              idf(t) * tf(t,d) * (k1 + 1) / (tf(t,d) + k1 * (1 - b + b * len(d) / avg_len))

idf(t):  rare terms count more ("prion" says more than "study")
tf:      more occurrences help, but saturate (k1 controls how fast)
length:  long docs match more words by chance, so their tf is discounted (b controls how much)
"""
from collections import Counter, defaultdict

import numpy as np
import regex as re
import Stemmer

# A short list of very common English words that carry no topical signal.
STOPWORDS = set("""
a an and are as at be but by for from has have he her his i if in into is it its of on or
our she so than that the their them then there these they this to was we were which while
who will with you your not no can may been being do does did had over under between
""".split())

_stemmer = Stemmer.Stemmer("english")
_word = re.compile(r"\p{L}[\p{L}\p{N}]*|\p{N}+")


def analyze(text, stem=True, stopwords=True):
    """Text -> list of index terms: lowercase, split into words, drop stopwords, stem."""
    words = _word.findall(text.lower())
    if stopwords:
        words = [w for w in words if w not in STOPWORDS]
    return _stemmer.stemWords(words) if stem else words


class BM25:
    def __init__(self, k1=0.9, b=0.4, stem=True, stopwords=True):
        self.k1, self.b = k1, b
        self.stem, self.stopwords = stem, stopwords

    def index(self, doc_ids, texts):
        self.doc_ids = list(doc_ids)
        postings = defaultdict(lambda: ([], []))  # term -> (doc indices, term counts)
        lengths = []
        for i, text in enumerate(texts):
            terms = analyze(text, self.stem, self.stopwords)
            lengths.append(len(terms))
            for term, tf in Counter(terms).items():
                postings[term][0].append(i)
                postings[term][1].append(tf)
        self.doc_len = np.array(lengths, dtype=np.float32)
        self.avg_len = self.doc_len.mean()
        n = len(self.doc_ids)
        # Inverted index: for each term, only the docs that contain it. A query
        # then touches a few short lists instead of scanning every document.
        self.postings = {t: (np.array(d), np.array(tf, dtype=np.float32)) for t, (d, tf) in postings.items()}
        # Lucene's idf variant: the +1 inside the log keeps it positive even for
        # terms in more than half the docs (the classic formula goes negative).
        self.idf = {t: np.log(1 + (n - len(d) + 0.5) / (len(d) + 0.5)) for t, (d, _) in self.postings.items()}
        return self

    def scores(self, query):
        scores = np.zeros(len(self.doc_ids), dtype=np.float32)
        norm = self.k1 * (1 - self.b + self.b * self.doc_len / self.avg_len)  # per-doc length penalty
        for term in analyze(query, self.stem, self.stopwords):
            if term not in self.postings:
                continue
            docs, tf = self.postings[term]
            scores[docs] += self.idf[term] * tf * (self.k1 + 1) / (tf + norm[docs])
        return scores

    def search(self, query, k=10):
        """Top-k (doc_id, score) pairs, best first."""
        scores = self.scores(query)
        top = np.argpartition(-scores, k)[:k]  # O(n) partial sort, then sort only the k winners
        top = top[np.argsort(-scores[top])]
        return [(self.doc_ids[i], float(scores[i])) for i in top]
