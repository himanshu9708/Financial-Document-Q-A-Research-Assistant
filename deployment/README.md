# FinDesk standalone deployment

Use this package to deploy the session demo in a separate repository. If you are deploying the full FinDesk repository, use `free_demo/demo.py` directly instead.

## Build or extract the package

From the full project root, run `python deployment/build_demo.py` to rebuild `deployment/FinDesk-demo.zip`. The builder combines the entry point and requirements in `deployment/` with shared assets from `free_demo/`. Keep both copies of the entry point and requirements in sync when updating the app.

Extract the ZIP before running it. The extracted folder contains the complete standalone app, including `viewport/index.html` and `.streamlit/config.toml`.

## Preview locally

From the extracted folder, use a clean Python 3.11 environment.

```bash
python -m pip install -r requirements.txt
python -m streamlit run demo.py
```

## Publish on Streamlit Community Cloud

1. Put the extracted contents in a new GitHub repository with `demo.py` at its root. Keep the subdirectories intact. Exclude credentials and private documents.
2. In [Community Cloud](https://share.streamlit.io/), select that repository, its branch, `demo.py` and Python 3.11.
3. Leave Secrets empty for search and PDF viewing. To enable generated answers, add `GROQ_API_KEY = "your-key-here"` in Secrets. Questions and retrieved excerpts go to Groq. Avoid confidential data.
4. Deploy, upload a searchable PDF, ask a question, open a citation and delete the file. Check that the conversation and preview clear.

Uploads and BM25 indexes stay in session memory. Use **Clear session** before leaving a shared device. Disconnected sessions may persist briefly. The demo allows up to three PDFs, each up to 10 MB, 200 pages and 800,000 extracted characters.
