# AI Innovation & Competitiveness Chatbot

A domain-specific chatbot for questions about AI innovation, industrial competitiveness, policy, compute, talent, and market developments. Answers are grounded in an RSS-derived news corpus and include source links.

## Architecture

- **CrewAI** orchestrates a News Researcher and an AI Competitiveness Expert.
- **LangChain RAG** retrieves relevant news passages.
- **Sentence Transformers** (`all-MiniLM-L6-v2`) creates local embeddings.
- **Chroma** stores the persistent vector index.
- **Chunking** (`rag/ingest.py`): articles are split on word boundaries into chunks of at most 250 tokens, counted with the embedding model's own tokenizer, with about 40 tokens of overlap between neighbouring chunks. With `[CLS]` and `[SEP]` a chunk is at most 252 tokens, inside MiniLM's 256-token input limit, so no part of a chunk is cut off at embedding time. The previous 350-word chunks were about 440 tokens at the median, and 82% of them were truncated. Splitting by word count could not fix this on the current corpus: even 120-word chunks left 3.4% over 256 tokens, because URLs, numbers and unspaced text produce many tokens per word.
- **Hybrid retrieval** (`rag/hybrid.py`): for each query, the top 20 vector candidates (Chroma) and the top 20 BM25 Okapi candidates (`rag/bm25.py`, hand-written, `k1=1.5`, `b=0.75`, built over every chunk in Chroma) are merged with Reciprocal Rank Fusion (`k=60`). The merged list is reranked by the cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2`, and the top 5 are returned, with at most one chunk per article unless there are fewer than 5 distinct articles. BM25 and the cross-encoder both score `"<article title>. <chunk text>"`, because a chunk from the middle of an article often never names its topic; the returned chunks keep their original text (`use_titles=True`). If the cross-encoder fails to load or predict, the RRF order is used. `get_retriever(hybrid=False)` keeps the original vector-only top-5 retriever.
- **Citation validation** (`crew/citations.py`): every chunk link retrieved during a query is recorded in `crew/tools.py`. After the crew finishes, `kickoff_query` checks each markdown link `[text](url)` in the answer against those links, after normalization (lowercase domain, no trailing slash). Links that were not retrieved lose their URL but keep their text, and a note is added. Answers with no links also get a note.
- **One retrieval per question**: `retrieve_context` and `retrieve_citations` share a per-question cache in `crew/tools.py`, so the same query runs hybrid retrieval and reranking once. The cache is cleared at the start of each `kickoff_query`.
- **GPT-5.6 Luna** generates cost-conscious answers.
- **Streamlit** provides the chat interface.

## Retrieval Evaluation

`data/eval/retrieval_eval.jsonl` holds 30 questions over the seed corpus (918 articles), each with the article links judged relevant (50 labels in total). Relevance is judged per article, because one article is split into several chunks. The labels were built by pooling: each system's top-10 results were merged, then judged by reading the title and opening text, plus a keyword search of the CSV for relevant articles that no system returned. Recall is therefore relative to this pool. The questions and labels were written with an AI assistant, not by independent annotators, and 30 questions is still a small set, so treat the numbers as indicative.

```bash
python -m rag.evaluate                    # Hit@5, Recall@5, MRR@5, seconds per query
python -m rag.evaluate --pool pool.md     # dump pooled candidates to label new questions
```

Result on the included set (k=5, CPU, 250-token chunks, 5,361 chunks):

| system | Hit@5 | Recall@5 | MRR@5 | sec/query |
|---|---|---|---|---|
| `vector`: vector only (original) | 0.933 | 0.806 | 0.819 | 0.010 |
| `hybrid_rrf`: hybrid, RRF order, titles, article dedupe | 0.967 | 0.825 | 0.900 | 0.042 |
| `rerank_notitle`: hybrid + rerank + dedupe, chunk text only | 0.900 | 0.792 | 0.806 | 0.674 |
| `rerank_nodedup`: hybrid + rerank + titles, no dedupe | 1.000 | 0.861 | 0.983 | 0.735 |
| `hybrid_rerank`: hybrid + rerank + titles + dedupe (default) | 1.000 | 0.861 | 0.983 | 0.711 |

On this set:

- The default pipeline finds a relevant article for every question (Hit@5 1.000), recovers the most relevant articles (Recall@5 0.861), and ranks a relevant article first for almost every question (MRR@5 0.983).
- Adding the article title is what makes reranking pay off. Without titles (`rerank_notitle`) the reranked pipeline is no better than vector-only. With titles, Hit@5 rises from 0.900 to 1.000, Recall@5 from 0.792 to 0.861, and MRR@5 from 0.806 to 0.983. The gain holds on both halves of the set: the first 15 questions (MRR 0.856 → 0.967) and the 15 added later (Recall 0.844 → 0.967, MRR 0.756 → 1.000).
- Titles also help without the reranker: `hybrid_rrf` with titles beats vector-only on all three metrics.
- Article dedupe makes no difference on this set once titles are used.
- Reranking costs about 0.7 s per query on CPU, against about 0.04 s for `hybrid_rrf`.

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
