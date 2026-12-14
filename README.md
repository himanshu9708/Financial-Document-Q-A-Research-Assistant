# FinDesk | Financial Document Q&A and Research Assistant

Upload a financial report, ask a question and open a citation to check the original PDF page. For example, upload two annual reports and ask “How did operating margins change for each company? Cite the figures used.”

## Choose an app

| | Session demo | Local research app |
|---|---|---|
| Entry point | [free_demo/demo.py](free_demo/demo.py) | [app/streamlit_app.py](app/streamlit_app.py) |
| Best for | Streamlit Community Cloud and temporary uploads | A persistent collection of financial reports |
| Search | BM25 keyword search | BM25 and ChromaDB vector search with FlashRank reranking |
| Storage | PDFs, extracted text and search indexes in session memory | Local PDFs, processed data and vector index |
| AI | Optional Groq answers | LangChain Q&A, evidence checks and research tools |

## Run the session demo

From the repository root, use Python 3.11. The commands below use macOS or Linux.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r free_demo/requirements.txt
python -m streamlit run free_demo/demo.py
```

Open the local URL printed by Streamlit. Choose a searchable PDF and select **Add to session**. Without a Groq key, you can search for passages and read matching pages. For generated answers, set the `GROQ_API_KEY` environment variable before starting Streamlit.

On phones, use **Chat**, **Files** and **PDF** after uploading. The demo starts empty. It accepts up to three PDFs per session, each up to 10 MB, 200 pages and 800,000 extracted characters. Scanned images need OCR before upload.

**Privacy.** Deleting a PDF also clears the conversation and preview. Use **Clear session** before leaving a shared device. A disconnected session may remain in memory briefly. With AI enabled, questions and retrieved passages go to Groq. Avoid confidential documents.

## Deploy this repository

In [Streamlit Community Cloud](https://share.streamlit.io/), select this repository, branch `main`, main file path `free_demo/demo.py` and Python 3.11. For generated answers, enter the following in the app’s Secrets settings, replacing the placeholder.

```toml
GROQ_API_KEY = "your-key-here"
```

Keep credentials out of Git. The demo uses [free_demo/requirements.txt](free_demo/requirements.txt). Changes to the ZIP alone do not update this deployment.

For a separate repository with only the demo, follow the [standalone deployment guide](deployment/README.md).

## Run the local research app

Use a separate Python 3.11 environment from the demo. From the repository root, run the following commands.

```bash
python3.11 -m venv .venv-research
source .venv-research/bin/activate
python -m pip install -r requirements.txt
test -f .env || cp .env.example .env
```

Set `GROQ_API_KEY` in your local `.env`, then run `python -m streamlit run app/streamlit_app.py`. Use **Upload PDF** to supply a company and fiscal year and index a report. Research mode searches all indexed companies.

To build the index from an existing collection in `data/raw/`, run these commands from the repository root.

```bash
python -m src.ingestion.build_processed_data
python -m src.ingestion.build_vector_index
```

## Testing and evaluation

For the session demo, install pytest in the demo environment and run the session tests.

```bash
python -m pip install pytest
python -m pytest -q tests/test_free_demo_session.py
```

For the research app, the [report benchmark](src/evaluation/findesk_reports.py) expects the FY2025 filings at `data/raw/amzn_2025_10k.pdf` and `data/raw/googl_2025_10k.pdf`. Its reference answers and page numbers are specific to those reports.

```bash
python -m src.evaluation.findesk_reports
python -m src.evaluation.findesk_reports --answers
```

The first command evaluates retrieval locally. The second also evaluates answers using Groq and RAGAS, sends evaluation content to external models and may hit API limits. Results go to `data/evaluation/`. These scores describe the research pipeline and do not measure the demo’s BM25 search.

## Dependency troubleshooting

- If the demo reports a PyArrow import error, check the first import failure in the logs. The demo pairs NumPy 1.26.4 with PyArrow 25.0.1. Verify that both pins are committed in `free_demo/requirements.txt`.
- If imports fail locally, run `python -m pip check` in the active environment and verify that you installed the requirements for the intended app.
- If only citations appear, check the Groq key and any rate-limit message. The demo allows two AI requests per minute per process across users.

## License

[MIT](LICENSE)
