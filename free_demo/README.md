# FinDesk session demo

This directory contains the Streamlit application for temporary PDF uploads. It starts empty and searches checked PDFs with BM25. It does not create embeddings or write uploads to the local research index.

## Run from the repository root

Use a clean Python 3.11 environment.

```bash
python -m pip install -r free_demo/requirements.txt
python -m streamlit run free_demo/demo.py
```

For Community Cloud, use `free_demo/demo.py` on branch `main`. See the [project README](../README.md) for deployment settings and dependency troubleshooting.

## Try the workflow

1. Choose a searchable PDF and select **Add to session**. Each session supports three PDFs, up to 10 MB, 200 pages and 800,000 extracted characters per file. There is no OCR.
2. Ask a question and open a citation to inspect the matching page. On phones, switch between **Chat**, **Files** and **PDF**.
3. Select two reports to compare metrics. Without a Groq key, the app provides search results and page previews only.
4. Delete a PDF to remove its in-memory search index and clear the chat and preview. Use **Clear session** to remove all uploads. Disconnected sessions may remain in memory briefly.

Set `GROQ_API_KEY` in the environment or Streamlit Secrets to enable answers. The app sends questions and selected passages to Groq and limits AI calls to two per minute per process across users. Avoid confidential data.
