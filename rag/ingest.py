# rag/ingest.py

import os
import re
import shutil
from functools import lru_cache
from glob import glob

import pandas as pd
from langchain_chroma import Chroma
from langchain_core.documents import Document
from tqdm import tqdm

from rag.embeddings import SentenceTransformerEmbeddings

# ---- Paths ----
PROJECT_ROOT = "."
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
# Chroma persistent directory (saved inside data/)
CHROMA_DIR = os.path.join(DATA_DIR, "vectorstore_news_ai")

# ---- Utils ----
def _latest_csv(data_dir: str) -> str:
    """Pick the newest news_articles_combined_*.csv from data/."""
    pattern = os.path.join(data_dir, "news_articles_combined_*.csv")
    files = sorted(glob(pattern))
    if not files:
        raise FileNotFoundError(f"No CSVs found at {pattern}")
    return files[-1]  # newest by lexicographic timestamp

def _coalesce_text(row) -> str:
    """Prefer full article 'text'; otherwise use title + description. Handles NaN/empty."""
    text = str(row.get("text", "") or "").strip()
    if len(text) >= 50:
        return text
    title = str(row.get("title", "") or "").strip()
    desc  = str(row.get("description", "") or "").strip()
    combo = f"{title}. {desc}".strip().strip(". ")
    return combo

@lru_cache(maxsize=None)
def _default_tokenizer(model_name: str = "all-MiniLM-L6-v2"):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name).tokenizer


def _split_long_word(word: str, max_tokens: int, count) -> list[str]:
    """Cut a single 'word' (e.g. a long URL or unspaced script) into pieces of <= max_tokens."""
    pieces, i = [], 0
    while i < len(word):
        size = len(word) - i
        while size > 1 and count(word[i:i + size]) > max_tokens:
            size //= 2
        pieces.append(word[i:i + size])
        i += size
    return pieces


def _chunk(text: str, max_tokens: int = 250, overlap: int = 40, tokenizer=None) -> list[str]:
    """Token-based chunking on word boundaries; returns [] for empty input.

    Each chunk holds at most `max_tokens` tokens of the embedding model's tokenizer
    (all-MiniLM-L6-v2 by default). With [CLS] and [SEP] added that is at most 252,
    inside MiniLM's 256-token input limit, so no part of a chunk is truncated at
    embedding time. Consecutive chunks share about `overlap` tokens of whole words.

    Word-count chunking cannot guarantee this: on the current corpus, even 120-word
    chunks still had 3.4% over 256 tokens (URLs, numbers and unspaced text tokenize
    into many pieces).
    """
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    if not text:
        return []
    tokenizer = tokenizer or _default_tokenizer()
    cache: dict[str, int] = {}

    def count(word: str) -> int:
        # BERT-style tokenizers split on whitespace first, so per-word counts add up exactly.
        if word not in cache:
            cache[word] = len(tokenizer.tokenize(word))
        return cache[word]

    words: list[str] = []
    for word in text.split():
        words.extend(_split_long_word(word, max_tokens, count) if count(word) > max_tokens else [word])
    counts = [count(word) for word in words]

    chunks, start = [], 0
    while True:
        end, total = start, 0
        while end < len(words) and total + counts[end] <= max_tokens:
            total += counts[end]
            end += 1
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            return chunks
        # Step back over whole words worth at most `overlap` tokens, always moving forward.
        back, shared = end, 0
        while back - 1 > start and shared + counts[back - 1] <= overlap:
            back -= 1
            shared += counts[back]
        start = back


def build_vectorstore(csv_path: str | None = None,
                      chroma_dir: str = CHROMA_DIR,
                      model_name: str = "all-MiniLM-L6-v2",
                      min_len: int = 20,
                      max_tokens: int = 250,
                      overlap: int = 40):
    """
    Load CSV from /data, clean + chunk, embed with SentenceTransformers, and
    write a persistent Chroma collection.

    Chunks are cut by the embedding model's own tokenizer: at most `max_tokens`
    tokens each (<= 252 with special tokens, under MiniLM's 256 limit), with about
    `overlap` tokens shared between neighbours.
    """
    if csv_path is None:
        csv_path = _latest_csv(DATA_DIR)

    print(f"📄 Loading CSV: {csv_path}")
    df = pd.read_csv(csv_path)

    # Build doc_text with fallbacks; handle empty strings and NaN safely
    df["doc_text"] = df.apply(_coalesce_text, axis=1)
    # Drop rows where doc_text is too short/empty
    df = df[df["doc_text"].str.len() >= min_len].reset_index(drop=True)
    print(f"✅ Rows after filtering: {len(df)}")

    # Chunk each article with the same tokenizer the embedding model uses
    embeddings = SentenceTransformerEmbeddings(model_name=model_name)
    docs: list[Document] = []
    for _, r in tqdm(df.iterrows(), total=len(df), desc="Chunking"):
        chunks = _chunk(r["doc_text"], max_tokens=max_tokens, overlap=overlap,
                        tokenizer=embeddings.model.tokenizer)
        for ch in chunks:
            if len(ch) < min_len:
                continue
            docs.append(
                Document(
                    page_content=ch,
                    metadata={
                        "source": str(r.get("source", "") or ""),
                        "title":  str(r.get("title", "") or ""),
                        "published": str(r.get("published", "") or ""),
                        "authors": str(r.get("authors", "") or ""),   # author may be empty; that's fine
                        "domain": str(r.get("domain", "") or ""),
                        "link":   str(r.get("link", "") or ""),
                    }
                )
            )
    print(f"🧩 Total chunks: {len(docs)}")

    # Rebuild from scratch so repeated ingestion cannot duplicate old chunks.
    if os.path.isdir(chroma_dir):
        shutil.rmtree(chroma_dir)
    os.makedirs(chroma_dir, exist_ok=True)
    Chroma.from_documents(
        docs,
        embedding=embeddings,
        collection_name="news-ai",
        persist_directory=chroma_dir,
    )
    print(f"💾 Chroma vector store saved to: {chroma_dir}")

if __name__ == "__main__":
    build_vectorstore()  # uses latest CSV in /data by default
    print("success")
