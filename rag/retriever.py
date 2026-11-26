import logging
import os

from langchain_chroma import Chroma

from rag.embeddings import SentenceTransformerEmbeddings
from rag.hybrid import HybridRetriever

logger = logging.getLogger(__name__)

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CHROMA_DIR = os.path.join(PROJECT_ROOT, "data", "vectorstore_news_ai")
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def load_reranker(model_name: str):
    try:
        from sentence_transformers import CrossEncoder

        return CrossEncoder(model_name)
    except Exception:  # noqa: BLE001 - network/model errors should not stop retrieval
        logger.exception("Could not load cross-encoder %s; using RRF order only", model_name)
        return None


def load_vectordb(model_name: str = "all-MiniLM-L6-v2") -> Chroma:
    return Chroma(
        collection_name="news-ai",
        embedding_function=SentenceTransformerEmbeddings(model_name=model_name),
        persist_directory=CHROMA_DIR,
    )


def get_retriever(
    k: int = 5,
    model_name: str = "all-MiniLM-L6-v2",
    hybrid: bool = True,
    candidate_k: int = 20,
    reranker_model: str = RERANKER_MODEL,
):
    vectordb = load_vectordb(model_name)
    if not hybrid:
        # Original behaviour: pure vector top-k.
        return vectordb.as_retriever(search_kwargs={"k": k})
    return HybridRetriever(
        vectordb,
        reranker=load_reranker(reranker_model),
        k=k,
        candidate_k=candidate_k,
    )
