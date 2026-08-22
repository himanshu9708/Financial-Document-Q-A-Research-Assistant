# Financial Document Q&A & Research Assistant

A LangChain-based financial document research assistant that uses hybrid
semantic + keyword retrieval, FlashRank reranking, LLM-powered question
answering, a tool-using agent, financial calculations, source-level
citations, and RAG evaluation to answer questions across multiple
companies' annual reports (10-Ks).

> All 10 phases are implemented: parsing, chunking, embeddings, hybrid
> retrieval with per-company filtering, FlashRank reranking, a LangChain
> RAG chain with evidence verification, a calculator + tools + agent, a
> FinQA/RAGAS evaluation harness, a Streamlit UI with upload, a FastAPI
> backend, a test suite, Docker/Compose, and CI.

## Why this project exists

Generic PDF → embed → vector DB → LLM demos are common. This project is
built to be more like a real financial-research tool:

- **Hybrid retrieval** (semantic + BM25) because financial text is full of
  exact numbers, tickers, and terminology that pure semantic search misses.
- **Reranking (FlashRank)** to push the most relevant evidence to the top
  before it reaches the LLM.
- **LangChain orchestration** end-to-end — prompts, retriever integration,
  tool calling, and a small agent — not just an LLM call at the end.
- **A real agent with real tools** (document search, comparison,
  calculator, optional web search) used only for questions that actually
  need multi-step research (e.g. comparing two companies).
- **Grounded answers with citations** — every answer traces back to a
  document name and page number, or the system says it doesn't know.
- **Actual evaluation** — retrieval metrics (Recall@K, Precision@K, MRR)
  and RAG metrics (RAGAS: faithfulness, answer relevance, etc.), measured
  on real experiments, not asserted.

## Architecture (target — built incrementally across phases)

```
Document Processing → Chunking → Embeddings → Semantic Retrieval
                                                        +
                                                  BM25 Retrieval
                                                        ↓
                                                Hybrid Retrieval
                                                        ↓
                                              FlashRank Reranking
                                                        ↓
                                              LangChain Orchestration
                                                        ↓
                                                LLM / LangChain Agent
                                                        ↓
                                              Evidence Verification
                                                        ↓
                                              Answer + Citations
```

For complex, multi-document questions, a LangChain **agent** chooses
between `search_documents`, `compare_documents`, `calculator`, and
(optionally) `web_search` tools before producing a final grounded answer.

## Tech stack

| Layer | Choice |
|---|---|
| Language | Python 3.11 (Conda env `enterprise-rag`) |
| Parsing | pypdf, PyMuPDF, pdfplumber |
| Chunking | langchain-text-splitters (`RecursiveCharacterTextSplitter`) |
| Embeddings | sentence-transformers (`all-MiniLM-L6-v2`) |
| Vector DB | ChromaDB (local) |
| Keyword search | BM25 (`rank-bm25`) |
| Reranking | FlashRank |
| Orchestration | LangChain |
| LLM | Groq API (`langchain-groq`) |
| Frontend | Streamlit |
| API (later) | FastAPI + Uvicorn |
| Retrieval eval | Recall@K, Precision@K, MRR (custom) |
| RAG eval | RAGAS |
| QA benchmark | FinQA |

## Project structure

```
financial-rag-assistant/
├── data/
│   ├── raw/            # downloaded 10-K PDFs (git-ignored) — see DATASET_SOURCES.md
│   ├── processed/      # parsed/chunked output (git-ignored)
│   └── evaluation/     # FinQA notes + eval artifacts — see FINQA_NOTES.md
├── notebooks/           # exploration notebooks, one per phase of analysis
├── src/
│   ├── ingestion/       # orchestrates parse → clean → chunk → embed → store
│   ├── parsing/         # PDF text/page/metadata extraction
│   ├── chunking/        # text splitting
│   ├── embeddings/      # sentence-transformers wrapper
│   ├── retrieval/       # semantic, BM25, hybrid retrievers
│   ├── reranking/       # FlashRank wrapper + hybrid+rerank pipeline
│   ├── generation/      # LangChain RAG chain: prompt, Groq LLM, citations
│   ├── agents/          # LangChain tools + agent
│   ├── evaluation/       # retrieval metrics, RAGAS harness
│   └── utils/           # shared helpers (config, logging, env loading)
├── app/
│   ├── streamlit_app.py # Phase 8-9
│   └── api.py           # Phase 9
├── tests/
├── .github/
│   └── workflows/
│       └── tests.yml    # Phase 10 CI
├── Dockerfile            # Phase 10
├── docker-compose.yml    # Phase 10
├── .dockerignore         # Phase 10
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Setup

```bash
# 1. Create and activate the Conda environment
conda create -n enterprise-rag python=3.11 -y
conda activate enterprise-rag

# 2. Verify you're using the right interpreter
python --version        # should print Python 3.11.x
which python             # should point inside the enterprise-rag env

# 3. Install dependencies
pip install -r requirements.txt
pip check

# 4. Set up environment variables
cp .env.example .env
# then edit .env and add your GROQ_API_KEY (https://console.groq.com/keys)
```

### Dependency troubleshooting

The pins in `requirements.txt` were chosen for compatibility as of this
project's spec, but your OS/Python patch version can still cause a
conflict. If `pip install -r requirements.txt` fails:

1. Read the actual error — note which package failed, not the whole log.
2. Check if it's a build-tool issue (e.g. missing C compiler) vs. a real
   version conflict.
3. Change the smallest number of pins possible to resolve it (usually just
   the one conflicting package, or the one package that depends on it).
4. Re-run `pip check` after any change.
5. Confirm the two "primary orchestration" imports still work:
   ```bash
   python -c "import langchain, langchain_groq; print('ok')"
   ```
6. Don't mass-upgrade everything and don't downgrade Python unless you've
   confirmed that's actually the cause.

`ragas` in particular is the most likely to conflict (it pulls in
`datasets`/`transformers` version ranges). If it won't install cleanly,
Phase 7 will fall back to a small custom evaluation script rather than
forcing the environment.

## Running the app

```bash
# Make sure the knowledge base is actually indexed first:
python -m src.ingestion.build_processed_data
python -m src.ingestion.build_vector_index

streamlit run app/streamlit_app.py
```

Select which companies to search in the sidebar, then ask a question.
Turn on "Research mode" for questions that compare companies or need a
calculation — that routes through Phase 6's LangChain agent instead of
a single retrieval pass. Use the sidebar's "Upload PDF" form to add
your own report (company/ticker + fiscal year required) — it's parsed,
chunked, embedded, and searchable immediately, no separate script run.

### FastAPI backend

```bash
uvicorn app.api:app --reload
```

```
GET  /            health check + currently indexed companies
GET  /documents    list indexed companies
POST /upload        multipart form: file (PDF), company, year
POST /ask            JSON: {"question": "...", "companies": [...]}  (companies optional)
```

Interactive docs at `http://127.0.0.1:8000/docs` once running.

## Testing

```bash
pytest tests/ -v
```

One test file per phase (`test_phase2_...` through `test_phase9_...`).
Most tests use the real dependencies (ChromaDB, FlashRank, rank-bm25,
Streamlit's `AppTest`, FastAPI's `TestClient`) against small synthetic
data — no mocks standing in for the actual retrieval/reranking logic.
A few tests need things this repo can't assume you have:

| Needs | Behavior if missing |
|---|---|
| `GROQ_API_KEY` | Real-LLM tests are skip-marked (`@pytest.mark.skipif`) — the rest of the suite still runs |
| Internet access | The FinQA download test (`test_phase7_evaluation.py`) catches the failure and skips itself |
| `ragas` installed cleanly | See "Dependency troubleshooting" above if it doesn't |

CI (`.github/workflows/tests.yml`) runs the full suite on every push/PR.
Add `GROQ_API_KEY` as a repo secret (Settings → Secrets → Actions) to
include the real-LLM tests in CI too; the workflow runs fine without it.

## Docker

Added in Phase 10, per section 31 of the spec — only after the app
already worked locally. One image runs either front door:

```bash
docker compose up --build
```

- Streamlit: `http://localhost:8501`
- FastAPI: `http://localhost:8000/docs`

`data/` and `chroma_db/` are bind-mounted (see `docker-compose.yml`), so
the indexed knowledge base survives a container restart — you don't
lose it and have to reindex every time. `.env` is read via `env_file:`,
never baked into the image.

The image includes `sentence-transformers`/PyTorch and FlashRank's
downloaded model weights, so it's a genuinely large image (multiple
GB) — expected for this stack, not a sign something's misconfigured.

## Deployment

Not deployed by default — the spec's guidance (section 31) is to get
the core system solid locally first, which is what Phases 1–9 did.
Two options that fit this project's shape, if you want to deploy it:

- **Hugging Face Spaces** (Docker SDK) — push this repo, add
  `GROQ_API_KEY` as a Space secret, point it at the `Dockerfile` above.
  Simplest option for a portfolio demo.
- **Render** — a Web Service pointed at the `Dockerfile`, with
  `GROQ_API_KEY` set as an environment variable and a persistent disk
  mounted at `/app/data` and `/app/chroma_db` (without one, the
  knowledge base resets on every redeploy).

Neither has been tested end-to-end as part of this project — treat the
above as a starting point, not a verified deployment guide.

## Dataset

- **Knowledge base:** 5 companies (Apple, Microsoft, Amazon, Tesla,
  Alphabet), one 10-K each to start (5–8 PDFs total). See
  [`data/raw/DATASET_SOURCES.md`](data/raw/DATASET_SOURCES.md) for
  verified SEC EDGAR links and the required file-naming convention.
- **Evaluation benchmark:** [FinQA](https://huggingface.co/datasets/ibm-research/finqa),
  used only to evaluate retrieval and answer quality — not part of the
  knowledge base. See
  [`data/evaluation/FINQA_NOTES.md`](data/evaluation/FINQA_NOTES.md).

## Project phases

| Phase | Scope |
|---|---|
| 1 | Environment, project structure, dataset setup *(this phase)* |
| 2 | PDF parsing, text cleaning, chunking |
| 3 | Embeddings, ChromaDB, BM25 + hybrid retrieval |
| 4 | FlashRank reranking |
| 5 | LangChain basic RAG |
| 6 | Citations, evidence handling, calculator tool, LangChain tools + agent |
| 7 | Multi-document research, retrieval evaluation, RAGAS evaluation |
| 8 | Streamlit application |
| 9 | User PDF upload, FastAPI |
| 10 | Testing, Docker, deployment, GitHub cleanup |

Each phase is implemented, validated, and committed before the next one
starts — no phase-skipping, no fabricated metrics or citations.

### Before pushing to GitHub

- [ ] Replace `[Your Name]` in `LICENSE` with your actual name.
- [ ] Confirm `.env` is *not* tracked (`git status` should not show it —
      `.gitignore` already excludes it).
- [ ] Double-check nothing under `data/raw/` or `data/processed/` besides
      the `.md` notes files and `.gitkeep` got committed (`git ls-files data/`).
- [ ] Add `GROQ_API_KEY` as a repo secret if you want CI to run the
      real-LLM tests too (optional — the workflow runs fine without it).

## License

See `LICENSE`.
