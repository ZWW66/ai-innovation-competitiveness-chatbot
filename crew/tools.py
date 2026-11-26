from __future__ import annotations

import re
import threading

from crewai.tools import tool
from langchain_core.documents import Document

from rag.retriever import get_retriever

STOP_WORDS = {
    "a", "about", "across", "after", "an", "and", "are", "as", "at",
    "be", "been", "before", "being", "between", "by", "can", "could",
    "during", "else", "etc", "for", "from", "had", "has", "have", "if",
    "in", "into", "is", "it", "its", "latest", "less", "more", "most",
    "new", "no", "not", "of", "on", "or", "over", "should", "than",
    "that", "the", "then", "these", "this", "those", "to", "under",
    "update", "updated", "was", "were", "when", "while", "with",
    "within", "without", "would", "yes",
}

_retriever = get_retriever(k=5)
_retriever_lock = threading.Lock()
# Per-question state, cleared by reset_retrieval_state() at the start of each kickoff:
# links of every chunk retrieved (to validate answer citations) and results per query
# (retrieve_context and retrieve_citations get the same query, so it is retrieved once).
_retrieved_links: set[str] = set()
_query_cache: dict[str, list[Document]] = {}


def _retrieve_docs(query: str) -> list[Document]:
    """Return top-k documents while serializing the shared native retriever."""
    key = " ".join(query.split())  # ignore whitespace differences between tool calls
    with _retriever_lock:
        if key not in _query_cache:
            _query_cache[key] = _retriever.invoke(query)
        docs = _query_cache[key]
        _retrieved_links.update(doc.metadata.get("link", "") for doc in docs if doc.metadata.get("link"))
        return list(docs)


def reset_retrieval_state() -> None:
    with _retriever_lock:
        _retrieved_links.clear()
        _query_cache.clear()


def get_retrieved_links() -> set[str]:
    with _retriever_lock:
        return set(_retrieved_links)


@tool("retrieve_context")
def retrieve_context(query: str) -> str:
    """Return concatenated text from the top matching news chunks."""
    docs = _retrieve_docs(query)
    return "\n\n".join((doc.page_content or "").strip() for doc in docs if doc.page_content)


@tool("retrieve_citations")
def retrieve_citations(query: str) -> str:
    """Return the top news snippets with source links."""
    lines = []
    for doc in _retrieve_docs(query):
        title = doc.metadata.get("title", "") or doc.metadata.get("source", "")
        link = doc.metadata.get("link", "")
        snippet = (doc.page_content or "").strip()
        if len(snippet) > 600:
            snippet = snippet[:600] + "..."
        lines.append(f"- {snippet}\n  [Source: {title}]({link})")
    return "\n".join(lines)


def _summarize_text(text: str, max_sentences: int = 5) -> str:
    sentences = re.split(r"(?<=[.!?])\s+", text)
    sentences = [sentence.strip() for sentence in sentences if len(sentence.strip()) > 40]
    return " ".join(sentences[:max_sentences])


@tool("summarize_text")
def summarize_text(text: str) -> str:
    """Return a short extractive summary."""
    return _summarize_text(text)


def _extract_keywords(text: str, top_k: int = 12) -> str:
    frequencies: dict[str, int] = {}
    for token in re.findall(r"[A-Za-z][A-Za-z\-]{2,}", text.lower()):
        if token not in STOP_WORDS:
            frequencies[token] = frequencies.get(token, 0) + 1
    ranked = sorted(frequencies.items(), key=lambda item: item[1], reverse=True)
    return ", ".join(word for word, _ in ranked[:top_k])


@tool("extract_keywords")
def extract_keywords(text: str) -> str:
    """Return comma-separated keywords."""
    return _extract_keywords(text)
