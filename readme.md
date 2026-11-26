# AI Innovation & Competitiveness Chatbot

A domain-specific chatbot for questions about AI innovation, industrial competitiveness, policy, compute, talent, and market developments. Answers are grounded in an RSS-derived news corpus and include source links.

## Architecture

- **CrewAI** orchestrates a News Researcher and an AI Competitiveness Expert.
- **LangChain RAG** retrieves relevant news passages.
- **Sentence Transformers** (`all-MiniLM-L6-v2`) creates local embeddings.
- **Chroma** stores the persistent vector index.
- **Hybrid retrieval** (`rag/hybrid.py`): for each query, the top 20 vector candidates (Chroma) and the top 20 BM25 Okapi candidates (`rag/bm25.py`, hand-written, `k1=1.5`, `b=0.75`, built over every chunk in Chroma) are merged with Reciprocal Rank Fusion (`k=60`). The merged list is reranked by the cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2`, and the top 5 are returned, with at most one chunk per article unless there are fewer than 5 distinct articles. If the cross-encoder fails to load or predict, the RRF order is used. `get_retriever(hybrid=False)` keeps the original vector-only top-5 retriever.
- **Citation validation** (`crew/citations.py`): every chunk link retrieved during a query is recorded in `crew/tools.py`. After the crew finishes, `kickoff_query` checks each markdown link `[text](url)` in the answer against those links, after normalization (lowercase domain, no trailing slash). Links that were not retrieved lose their URL but keep their text, and a note is added. Answers with no links also get a note.
- **One retrieval per question**: `retrieve_context` and `retrieve_citations` share a per-question cache in `crew/tools.py`, so the same query runs hybrid retrieval and reranking once. The cache is cleared at the start of each `kickoff_query`.

## Retrieval Evaluation

`data/eval/retrieval_eval.jsonl` holds 15 questions, each with the article links judged relevant (30 labels in total). Relevance is judged per article, because one article is split into several chunks. The labels were built by pooling: each system's top-10 results were merged, then judged by reading the title and opening text, plus a keyword search of the CSV for relevant articles that no system returned. Recall is therefore relative to this pool. With 15 questions the set is small, so treat the numbers as indicative.

```bash
python -m rag.evaluate                    # Hit@5, Recall@5, MRR@5, seconds per query
python -m rag.evaluate --pool pool.md     # dump pooled candidates to label new questions
```

Result on the included set (k=5, CPU):

| system | Hit@5 | Recall@5 | MRR@5 | sec/query |
|---|---|---|---|---|
| `vector`: vector only (original) | 0.867 | 0.761 | 0.756 | 0.012 |
| `hybrid_rrf`: hybrid, RRF order, article dedupe | 1.000 | 0.794 | 0.839 | 0.024 |
| `rerank_nodedup`: hybrid + rerank, no dedupe | 1.000 | 0.739 | 0.933 | 1.393 |
| `hybrid_rerank`: hybrid + rerank + dedupe (default) | 1.000 | 0.756 | 0.933 | 1.390 |

The hybrid retriever keeps only the best chunk of each article in the final top 5 (`dedupe_articles=True`) and fills any remaining slots with the skipped chunks. On this set:

- Hybrid retrieval finds at least one relevant article for every question, and reranking ranks a relevant article first more often (MRR 0.756 → 0.933).
- Article dedupe raises reranked recall from 0.739 to 0.756. The reranked pipeline is still slightly below vector-only on recall. In the per-question results, the cross-encoder prefers some on-topic articles that are not labeled relevant (for example, radiology articles for the clinical-consultation question).
- Reranking costs about 1.4 s per query on CPU.
- **GPT-5.6 Luna** generates cost-conscious answers.
- **Streamlit** provides the chat interface.

## Project Structure

```text
ai-innovation-competitiveness-chatbot/
├── crew/                 # Agents, tasks, tools, and LLM configuration
├── data/
│   ├── news_articles_combined_*.csv
│   └── vectorstore_news_ai/
├── frontend/app.py       # Streamlit application
├── news_ingestion/       # RSS/Atom collection pipeline
├── rag/                  # Embeddings, ingestion, and retrieval
├── tests/
├── .env.example
└── requirements.txt
```

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U -r requirements.txt
cp .env.example .env
```

Add your OpenAI API key to `.env`:

```dotenv
OPENAI_API_KEY=sk-xxxx...
```

The chatbot uses `gpt-5.6-luna` with reasoning disabled and a 1,500-token output cap.

## Run

If the included vectorstore is present, launch the application directly:

```bash
streamlit run frontend/app.py
```

The backend smoke test is optional:

```bash
python -m crew.main
```

## Refresh the News Corpus

Fast RSS/Atom collection is the default:

```bash
python -m news_ingestion.scrape_news
```

Useful alternatives:

```bash
# Small reproducibility check without merging existing data
python -m news_ingestion.scrape_news --max-per-source 5 --no-merge

# Slower run that downloads missing article bodies
python -m news_ingestion.scrape_news --full-text
```

The scraper uses 35 AI-focused sources and provides bounded concurrency, short retries, relevance filtering, URL normalization, deduplication, per-host throttling, and incremental CSV merging.

Rebuild the vectorstore after refreshing the CSV:

```bash
python -m rag.ingest
```

Ingestion recreates the Chroma collection from scratch, preventing duplicate chunks across repeated builds.

## Tests

```bash
python -m unittest discover -s tests -v
```

## Notes

- `.env` and local virtual environments are excluded from Git.
- Streamlit file watching is disabled because Transformers exposes optional vision modules that this text-only application does not use.
- The included CSV and vectorstore make the application runnable after cloning; both can be regenerated from the documented pipeline.
