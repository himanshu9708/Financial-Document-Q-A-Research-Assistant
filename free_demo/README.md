# FinDesk | Free read-only demo

This deployment includes Amazon and Alphabet FY2025 public annual reports, their text and a page viewer. It runs BM25 search in memory. It omits ChromaDB, neural reranking, research agents, uploads and deletion. Optional Groq generation uses at most two requests per minute per process. This is a demo safeguard, not a billing cap. Keep Groq on the free plan or omit the key entirely. Results can differ from the desktop benchmark.

## Launch

1. Extract FinDesk-demo.zip into a new GitHub repository you control. Include the hidden .streamlit/config.toml. Keep demo.py at the repository root. Do not upload your original project folder, credentials or private reports.
2. At https://share.streamlit.io choose Create app, connect the repository and select demo.py. In Advanced settings select Python 3.11.
3. For search and PDF viewing only, leave Secrets empty. For AI answers add GROQ_API_KEY = "your-free-key" to the Streamlit Secrets box, never the repository. Check your Groq account is on its free plan. Questions and retrieved passages are sent to Groq only when enabled.
4. Deploy. Test an Amazon question, open a citation, switch pages and check that the sidebar has no upload or deletion actions. Community Cloud can sleep and restart. Session history is temporary.

## Local preview

From the extracted directory use Python 3.11 in a clean virtual environment.

    python -m pip install -r requirements.txt
    python -m streamlit run demo.py

To regenerate the archive in the original project, run python deployment/build_demo.py from the original project root. Review both PDFs before sharing.
