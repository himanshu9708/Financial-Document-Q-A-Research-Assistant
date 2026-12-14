# FinDesk | Free session demo

This deployment includes Amazon and Alphabet FY2025 public annual reports, their text and a page viewer. It runs BM25 search in memory. It omits ChromaDB, neural reranking, and research agents. Optional Groq generation uses at most two requests per minute per process. This is a demo safeguard, not a billing cap. Keep Groq on the free plan or omit the key entirely. Results can differ from the desktop benchmark.

## Session PDFs

Open Upload PDF, choose a searchable PDF and select Add to session. My PDFs searches only the checked uploads. Samples searches the bundled public reports. The app keeps up to three PDFs (10 MB, 200 pages and 800,000 extracted characters each), their text and their indexes in session memory. No OCR. Deleting an upload also clears the conversation and preview. Use Clear all session PDFs and chat before leaving a shared device. Streamlit may retain disconnected sessions briefly before cleanup. Groq processes submitted questions and selected passages separately. Avoid confidential data.

## Launch

1. Extract FinDesk-demo.zip into a new GitHub repository you control. Include the hidden .streamlit/config.toml. Keep demo.py at the repository root. Do not upload your original project folder, credentials or private reports.
2. At https://share.streamlit.io choose Create app, connect the repository and select demo.py. In Advanced settings select Python 3.11.
3. For search and PDF viewing only, leave Secrets empty. For AI answers add GROQ_API_KEY = "your-free-key" to the Streamlit Secrets box, never the repository. Check your Groq account is on its free plan. Questions and retrieved passages are sent to Groq only when enabled.
4. Deploy. Test an Amazon question, open a citation, switch pages and upload a test PDF, then delete it. Community Cloud can sleep and restart. Session history is temporary.

## Local preview

From the extracted directory use Python 3.11 in a clean virtual environment.

    python -m pip install -r requirements.txt
    python -m streamlit run demo.py

To regenerate the archive in the original project, run python deployment/build_demo.py from the original project root. Review both PDFs before sharing.
