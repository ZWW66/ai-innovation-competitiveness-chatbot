"""Minimal BM25 Okapi, written by hand so every term of the formula is visible.

score(q, d) = sum over query terms t of
    IDF(t) * tf(t, d) * (k1 + 1) / (tf(t, d) + k1 * (1 - b + b * |d| / avgdl))

IDF(t) = log(1 + (N - df(t) + 0.5) / (df(t) + 0.5))
"""
from __future__ import annotations

import math
import re
from collections import Counter

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase and split on anything that is not a letter or digit."""
    return _TOKEN.findall((text or "").lower())


class BM25:
    def __init__(self, corpus: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1  # term-frequency saturation: larger = repeated terms keep adding score
        self.b = b    # length normalization: 0 = ignore length, 1 = fully normalize
        self.doc_tfs = [Counter(tokenize(doc)) for doc in corpus]  # tf(t, d) per document
        self.doc_lens = [sum(tf.values()) for tf in self.doc_tfs]  # |d| in tokens
        self.n_docs = len(corpus)                                   # N
        self.avgdl = sum(self.doc_lens) / self.n_docs if self.n_docs else 0.0
        df = Counter(term for tf in self.doc_tfs for term in tf)    # df(t): docs containing t
        # The "1 +" inside the log keeps IDF positive even when a term is in most documents.
        self.idf = {
            term: math.log(1 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def score(self, query: str, index: int) -> float:
        tf = self.doc_tfs[index]
        # Length factor: > 1 for longer-than-average docs, which shrinks their tf contribution.
        length_norm = 1 - self.b + self.b * self.doc_lens[index] / (self.avgdl or 1.0)
        total = 0.0
        # set(): a term repeated in the query counts once (classic BM25 with k3 = 0).
        for term in set(tokenize(query)):
            freq = tf.get(term, 0)
            if freq == 0:
                continue  # terms absent from the doc (or the whole corpus) add nothing
            total += self.idf[term] * freq * (self.k1 + 1) / (freq + self.k1 * length_norm)
        return total

    def top_n(self, query: str, n: int) -> list[tuple[int, float]]:
        """Return (doc index, score) for the n best documents with a positive score."""
        scored = [(i, self.score(query, i)) for i in range(self.n_docs)]
        scored = [item for item in scored if item[1] > 0]
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:n]
