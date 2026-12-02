"""Offline retrieval evaluation: vector-only vs hybrid (RRF) vs hybrid + cross-encoder rerank.

Eval file (JSONL), one question per line:
    {"query": "...", "relevant_links": ["https://...", ...]}
Relevance is judged per article link, since one article is split into several chunks.

    python -m rag.evaluate                 # print Hit@k, Recall@k, MRR@k and latency
    python -m rag.evaluate --pool out.md   # dump pooled candidates to label new queries
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import time

from rag.hybrid import HybridRetriever
from rag.retriever import PROJECT_ROOT, RERANKER_MODEL, load_reranker, load_vectordb

EVAL_FILE = os.path.join(PROJECT_ROOT, "data", "eval", "retrieval_eval.jsonl")


# ---- Metrics (inputs: links of the ranked chunks, the set of relevant links) ----

def hit_at_k(ranked_links: list[str], relevant: set[str], k: int) -> float:
    """1 if any of the top-k chunks comes from a relevant article."""
    return 1.0 if any(link in relevant for link in ranked_links[:k]) else 0.0


def recall_at_k(ranked_links: list[str], relevant: set[str], k: int) -> float:
    """Share of relevant articles that appear in the top-k chunks."""
    if not relevant:
        return 0.0
    return len(relevant & set(ranked_links[:k])) / len(relevant)


def mrr_at_k(ranked_links: list[str], relevant: set[str], k: int) -> float:
    """1 / rank of the first relevant chunk (0 if none in the top k)."""
    for rank, link in enumerate(ranked_links[:k], start=1):
        if link in relevant:
            return 1.0 / rank
    return 0.0


def load_eval_set(path: str = EVAL_FILE) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def build_systems(k: int, candidate_k: int = 20) -> dict:
    """Share one Chroma instance and one reranker; ablations switch off one feature each."""
    vectordb = load_vectordb()
    reranker = load_reranker(RERANKER_MODEL)
    rrf_only = HybridRetriever(vectordb, reranker=None, k=k, candidate_k=candidate_k)
    reranked = copy.copy(rrf_only)  # same corpus and BM25 index, only the reranker differs
    reranked.reranker = reranker
    reranked_no_dedupe = copy.copy(reranked)  # ablation: no article dedupe
    reranked_no_dedupe.dedupe_articles = False
    # ablation: chunk text only, no title, for BM25 and the reranker (needs its own BM25 index)
    reranked_no_titles = HybridRetriever(
        vectordb, reranker=reranker, k=k, candidate_k=candidate_k, use_titles=False
    )
    return {
        "vector": vectordb.as_retriever(search_kwargs={"k": k}),
        "hybrid_rrf": rrf_only,
        "rerank_notitle": reranked_no_titles,
        "rerank_nodedup": reranked_no_dedupe,
        "hybrid_rerank": reranked,
    }


def evaluate(systems: dict, eval_set: list[dict], k: int) -> dict[str, dict[str, float]]:
    results = {}
    for name, retriever in systems.items():
        totals = {"hit": 0.0, "recall": 0.0, "mrr": 0.0, "seconds": 0.0}
        for item in eval_set:
            relevant = set(item["relevant_links"])
            start = time.perf_counter()
            docs = retriever.invoke(item["query"])
            totals["seconds"] += time.perf_counter() - start
            links = [doc.metadata.get("link", "") for doc in docs]
            totals["hit"] += hit_at_k(links, relevant, k)
            totals["recall"] += recall_at_k(links, relevant, k)
            totals["mrr"] += mrr_at_k(links, relevant, k)
        results[name] = {key: value / len(eval_set) for key, value in totals.items()}
    return results


def write_pool(systems: dict, eval_set: list[dict], path: str, depth: int = 10) -> None:
    """Union of each system's top-`depth` articles per query, for manual relevance labeling."""
    lines = []
    for item in eval_set:
        lines.append(f"## {item['query']}")
        seen = {}
        for name, retriever in systems.items():
            for doc in retriever.invoke(item["query"]):
                link = doc.metadata.get("link", "")
                snippet = " ".join((doc.page_content or "").split())[:200]
                seen.setdefault(link, (doc.metadata.get("title", ""), snippet, set()))[2].add(name)
        for link, (title, snippet, found_by) in seen.items():
            lines.append(f"- [{title}]({link})  <- {', '.join(sorted(found_by))}\n  > {snippet}")
        lines.append("")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--file", default=EVAL_FILE)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--pool", metavar="OUT", help="write pooled top-10 candidates instead of scoring")
    args = parser.parse_args()

    eval_set = load_eval_set(args.file)
    if args.pool:
        write_pool(build_systems(k=10), eval_set, args.pool)
        print(f"Wrote pooled candidates for {len(eval_set)} queries to {args.pool}")
        return

    results = evaluate(build_systems(k=args.k), eval_set, args.k)
    print(f"{len(eval_set)} queries, k={args.k}")
    print(f"{'system':<14} {'Hit@k':>7} {'Recall@k':>9} {'MRR@k':>7} {'sec/query':>10}")
    for name, m in results.items():
        print(f"{name:<14} {m['hit']:>7.3f} {m['recall']:>9.3f} {m['mrr']:>7.3f} {m['seconds']:>10.3f}")


if __name__ == "__main__":
    main()
