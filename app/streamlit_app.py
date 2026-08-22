"""
streamlit_app.py

The Streamlit frontend from section 28 of the project spec:

    Financial Document Assistant
    ---------------------------------
    Upload PDF          [ Upload ]        <- placeholder; wired up in Phase 9
    ---------------------------------
    Available Documents
    [x] Apple  [x] Microsoft  ...
    ---------------------------------
    Ask a Question
    [__________________]  [ Ask ]
    ---------------------------------
    Answer
    ...
    ---------------------------------
    Sources
    Apple 2025 — Page 31

This page is a thin layer over Phase 5-7's actual pipeline
(generation.rag_chain.answer_question, agents.agent.run_agent) --
no retrieval or prompting logic lives here, only display code. That
keeps "what context was sent to the LLM" answerable by reading
src/generation/rag_chain.py, not by reading this file.

Run with:
    streamlit run app/streamlit_app.py
"""

import sys
from pathlib import Path

import streamlit as st
from pypdf.errors import PdfReadError

# So "from src...." imports resolve regardless of the working directory
# streamlit run was invoked from.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.agents.agent import run_agent
from src.embeddings.embedder import load_embedding_model
from src.generation.llm import load_llm
from src.generation.rag_chain import answer_question
from src.ingestion.build_vector_index import DEFAULT_BM25_INDEX_PATH
from src.ingestion.upload_handler import process_uploaded_pdf
from src.reranking.flashrank_reranker import load_reranker
from src.retrieval.bm25_retriever import load_bm25_index
from src.retrieval.vector_store import get_chroma_client, get_or_create_collection, list_indexed_companies

st.set_page_config(page_title="Financial Document Assistant", page_icon="📊", layout="wide")


# ---------------------------------------------------------------------------
# Cached resources -- loaded once per server process, not on every rerun.
# Streamlit reruns this whole script on every interaction (a checkbox click,
# a button press), so anything expensive to load (models, the vector index)
# must be cached or the app would reload them constantly.
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading embedding model...")
def get_embedding_model():
    return load_embedding_model()


@st.cache_resource(show_spinner="Loading FlashRank reranker...")
def get_reranker():
    return load_reranker()


@st.cache_resource(show_spinner="Connecting to the knowledge base...")
def get_collection():
    client = get_chroma_client(str(PROJECT_ROOT / "chroma_db"))
    return get_or_create_collection(client)


@st.cache_resource(show_spinner="Loading BM25 index...")
def get_bm25_index():
    bm25_path = PROJECT_ROOT / DEFAULT_BM25_INDEX_PATH
    if not bm25_path.exists():
        return None
    return load_bm25_index(str(bm25_path))


# The LLM is loaded lazily (only when a question is actually asked, not at
# page load) and NOT cached with st.cache_resource, since load_llm() can
# raise ValueError when GROQ_API_KEY is missing -- we want that error
# surfaced as a friendly st.error() at ask-time, not a crash on page load.
def get_llm_or_show_error():
    try:
        return load_llm()
    except ValueError as error:
        st.error(str(error))
        return None


# ---------------------------------------------------------------------------
# Sidebar: upload placeholder + document selection + advanced settings
# ---------------------------------------------------------------------------

st.sidebar.header("Upload PDF")
with st.sidebar.form("upload_form", clear_on_submit=True):
    uploaded_file = st.file_uploader("Financial report (PDF)", type="pdf")
    upload_company = st.text_input("Company / ticker", placeholder="e.g. NVDA")
    upload_year = st.number_input("Fiscal year", min_value=1990, max_value=2100, value=2024, step=1)
    upload_submitted = st.form_submit_button("Upload & Index")

if upload_submitted:
    if uploaded_file is None:
        st.sidebar.warning("Choose a PDF first.")
    else:
        with st.spinner("Parsing, chunking, and embedding the document..."):
            try:
                summary = process_uploaded_pdf(
                    uploaded_file.getvalue(),
                    uploaded_file.name,
                    upload_company,
                    upload_year,
                    get_collection(),
                    embedding_model=get_embedding_model(),
                )
            except (ValueError, PdfReadError) as error:
                st.sidebar.error(str(error))
            else:
                # The BM25 index was just rebuilt on disk -- clear the
                # cached copy so the next search reloads it instead of
                # using the stale pre-upload version.
                get_bm25_index.clear()
                st.sidebar.success(
                    f"Indexed {summary['filename']} — {summary['num_chunks']} chunks "
                    f"from {summary['num_pages']} pages."
                )
                st.rerun()

st.sidebar.header("Available Documents")
collection = get_collection()
indexed_companies = list_indexed_companies(collection)

if not indexed_companies:
    st.sidebar.info(
        "No documents indexed yet. Add PDFs to data/raw/, then run:\n\n"
        "python -m src.ingestion.build_processed_data\n"
        "python -m src.ingestion.build_vector_index"
    )
    selected_companies = []
else:
    selected_companies = [
        company for company in indexed_companies
        if st.sidebar.checkbox(company, value=True, key=f"doc_{company}")
    ]

research_mode = st.sidebar.checkbox(
    "Research mode (multi-company comparison & calculations)",
    value=False,
    help="Uses the LangChain agent (search_documents / compare_documents / "
         "calculator) instead of a single retrieval pass. Slower, but handles "
         "questions that compare companies or need arithmetic.",
)

with st.sidebar.expander("⚙️ Advanced"):
    final_top_k = st.number_input("Number of source chunks", min_value=1, max_value=15, value=6)
    verify_evidence = st.checkbox("Verify evidence before answering", value=True)
    show_debug = st.checkbox("Show retrieved evidence (debug)", value=False)


# ---------------------------------------------------------------------------
# Main area
# ---------------------------------------------------------------------------

st.title("💬 Financial Document Assistant")

question = st.text_input(
    "Ask a question about the selected documents",
    placeholder="e.g. What was Apple's revenue growth in fiscal 2024?",
)
ask_clicked = st.button("Ask", type="primary")

if ask_clicked:
    bm25_index = get_bm25_index()

    if not question.strip():
        st.warning("Type a question first.")
    elif not indexed_companies:
        st.warning("No documents are indexed yet -- see the sidebar for how to add some.")
    elif bm25_index is None:
        st.error(
            f"No BM25 index found at {DEFAULT_BM25_INDEX_PATH}. "
            f"Run `python -m src.ingestion.build_vector_index` first."
        )
    elif not selected_companies:
        st.warning("Select at least one document in the sidebar to search.")
    else:
        llm = get_llm_or_show_error()
        if llm is not None:
            embedding_model = get_embedding_model()
            reranker = get_reranker()

            with st.spinner("Searching documents and generating an answer..."):
                if research_mode:
                    agent_result = run_agent(
                        question, collection, bm25_index,
                        llm=llm, reranker=reranker, embedding_model=embedding_model,
                    )
                    st.session_state["last_answer"] = agent_result["answer"]
                    st.session_state["last_sources"] = None
                    st.session_state["last_tool_calls"] = agent_result["tool_calls"]
                    st.session_state["last_debug_chunks"] = None
                else:
                    result = answer_question(
                        question, collection, bm25_index,
                        llm=llm, reranker=reranker, embedding_model=embedding_model,
                        final_top_k=final_top_k, verify_evidence=verify_evidence,
                        companies=selected_companies,
                    )
                    st.session_state["last_answer"] = result["answer"]
                    st.session_state["last_sources"] = result["sources"]
                    st.session_state["last_tool_calls"] = None
                    st.session_state["last_debug_chunks"] = result["retrieved_chunks"]

# Persisted display -- Streamlit reruns the whole script on every widget
# interaction, so the last answer is kept in session_state rather than a
# local variable, or it would disappear the moment someone toggles a
# sidebar checkbox after asking a question.
if "last_answer" in st.session_state:
    st.subheader("Answer")
    st.write(st.session_state["last_answer"])

    if st.session_state.get("last_sources"):
        st.subheader("Sources")
        for i, source in enumerate(st.session_state["last_sources"], start=1):
            st.markdown(f"{i}. **{source['document_name']}** — Page {source['page_number']}")

    if st.session_state.get("last_tool_calls"):
        with st.expander("🔧 Tool calls (research mode)"):
            for call in st.session_state["last_tool_calls"]:
                st.markdown(f"**{call['tool']}**(`{call['input']}`)")
                st.text(call["output"])

    if show_debug and st.session_state.get("last_debug_chunks"):
        with st.expander("🔍 Retrieved evidence (debug)"):
            for i, chunk in enumerate(st.session_state["last_debug_chunks"], start=1):
                st.markdown(
                    f"**{i}. {chunk['document_name']}**, page {chunk['page_number']} "
                    f"— rerank score {chunk.get('rerank_score', chunk['score']):.3f}"
                )
                st.text(chunk["text"])
