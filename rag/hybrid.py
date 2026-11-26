"""Hybrid retrieval: vector + BM25 candidates, fused with RRF, then cross-encoder rerank."""
from __future__ import annotations

import logging

from langchain_core.documents import Document

from rag.bm25 import BM25

logger = logging.getLogger(__name__)


def _doc_key(doc: Document) -> tuple[str, str]:
    """Identify a chunk by (link, text) so the same chunk from both retrievers merges."""
    return (doc.metadata.get("link", "") or "", doc.page_content or "")


def reciprocal_rank_fusion(ranked_lists: list[list[Document]], k: int = 60) -> list[tuple[Document, float]]:
    """RRF: score(d) = sum over lists of 1 / (k + rank_in_list), rank starting at 1.

    Only ranks are used, never raw scores, so cosine similarities and BM25
    scores (which live on different scales) never have to be compared.
    """
    scores: dict[tuple[str, str], float] = {}
    docs: dict[tuple[str, str], Document] = {}
    for ranked in ranked_lists:
        for rank, doc in enumerate(ranked, start=1):
            key = _doc_key(doc)
            docs.setdefault(key, doc)
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
    fused = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    return [(docs[key], score) for key, score in fused]


class HybridRetriever:
    def __init__(self, vectordb, reranker=None, k: int = 5, candidate_k: int = 20, rrf_k: int = 60):
        self.vectordb = vectordb
        self.reranker = reranker  # anything with .predict(list[(query, text)]) -> scores, or None
        self.k = k
        self.candidate_k = candidate_k
        self.rrf_k = rrf_k

        # BM25 needs the whole corpus up front: reuse every chunk already stored in Chroma.
        stored = vectordb.get(include=["documents", "metadatas"])
        self.corpus = [
            Document(page_content=text or "", metadata=meta or {})
            for text, meta in zip(stored["documents"], stored["metadatas"])
        ]
        self.bm25 = BM25([doc.page_content for doc in self.corpus])

    def invoke(self, query: str) -> list[Document]:
        vector_hits = self.vectordb.similarity_search(query, k=self.candidate_k)
        bm25_hits = [self.corpus[i] for i, _ in self.bm25.top_n(query, self.candidate_k)]
        fused = reciprocal_rank_fusion([vector_hits, bm25_hits], k=self.rrf_k)
        candidates = [doc for doc, _ in fused]

        if self.reranker is not None and candidates:
            try:
                pairs = [(query, doc.page_content) for doc in candidates]
                scores = self.reranker.predict(pairs)
                order = sorted(range(len(candidates)), key=lambda i: float(scores[i]), reverse=True)
                return [candidates[i] for i in order[: self.k]]
            except Exception:  # noqa: BLE001 - a broken reranker must not break answering
                logger.exception("Cross-encoder rerank failed; falling back to RRF order")
        return candidates[: self.k]
