# AI Innovation & Competitiveness Chatbot

A domain-specific chatbot for questions about AI innovation, industrial competitiveness, policy, compute, talent, and market developments. Answers are grounded in an RSS-derived news corpus and include source links.

## Architecture

- **CrewAI** orchestrates a News Researcher and an AI Competitiveness Expert.
- **LangChain RAG** retrieves relevant news passages.
- **Sentence Transformers** (`all-MiniLM-L6-v2`) creates local embeddings.
- **Chroma** stores the persistent vector index.
- **Hybrid retrieval** (`rag/hybrid.py`): for each query, the top 20 vector candidates (Chroma) and the top 20 BM25 Okapi candidates (`rag/bm25.py`, hand-written, `k1=1.5`, `b=0.75`, built over every chunk in Chroma) are merged with Reciprocal Rank Fusion (`k=60`). The merged list is reranked by the cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2`, and the top 5 are returned. If the cross-encoder fails to load or predict, the RRF order is used. `get_retriever(hybrid=False)` keeps the original vector-only top-5 retriever.
- **Citation validation** (`crew/citations.py`): every chunk link retrieved during a query is recorded in `crew/tools.py`. After the crew finishes, `kickoff_query` checks each markdown link `[text](url)` in the answer against those links, after normalization (lowercase domain, no trailing slash). Links that were not retrieved lose their URL but keep their text, and a note is added. Answers with no links also get a note.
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
