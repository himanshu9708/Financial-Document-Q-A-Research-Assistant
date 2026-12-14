"""FinDesk. Run with streamlit run app/streamlit_app.py."""
import sys
from pathlib import Path

import streamlit as st
from pypdf.errors import PdfReadError

# So "from src...." imports resolve regardless of the working directory
# streamlit run was invoked from.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from app.reader import open_pdf, viewer, pdf_path
from src.agents.agent import run_agent
from src.embeddings.embedder import load_embedding_model
from src.generation.llm import load_llm
from src.generation.rag_chain import answer_question
from src.ingestion.build_vector_index import DEFAULT_BM25_INDEX_PATH
from src.ingestion.document_manager import delete_document, document_lock, identical_copies, document_groups
from src.ingestion.upload_handler import process_uploaded_pdf
from src.reranking.flashrank_reranker import load_reranker
from src.retrieval.bm25_retriever import load_bm25_index
from src.retrieval.vector_store import get_chroma_client, get_or_create_collection, list_indexed_companies

st.set_page_config(page_title="Financial Document Assistant", page_icon="◈", layout="wide")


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
state = st.session_state
state.setdefault("history", [])
st.markdown("<style>" + Path(__file__).with_name("findesk.css").read_text() + "</style>",
            unsafe_allow_html=True)
collection = get_collection()
groups = document_groups(collection)
indexed, saved, missing = groups.values()
metadata = {m["document_name"]: m for m in collection.get(include=["metadatas"])["metadatas"]}
if "reader" in state and state.reader["name"] not in indexed + saved:
    del state.reader
if "notice" in state:
    st.toast(state.pop("notice"))


@st.dialog("Upload PDF")
def upload(existing=None):
    with st.form("upload_form"):
        if existing:
            st.write(existing)
        else:
            uploaded = st.file_uploader("Financial report", type="pdf")
        company = st.text_input("Company / ticker", placeholder="e.g. AMZN")
        year = st.number_input("Fiscal year", 1990, 2100, 2025)
        submit = st.form_submit_button("Index report" if existing else "Upload & index", type="primary")
    if submit:
        if not existing and not uploaded:
            st.warning("Choose a PDF first.")
            return
        if not company.strip():
            st.warning("Enter a company or ticker.")
            return
        try:
            with document_lock, st.spinner("Reading pages and indexing the report…"):
                data = pdf_path(PROJECT_ROOT, existing).read_bytes() if existing else uploaded.getvalue()
                result = process_uploaded_pdf(data, existing or uploaded.name, company, year, collection,
                                              embedding_model=get_embedding_model())
                get_bm25_index.clear()
        except (ValueError, OSError, PdfReadError) as error:
            st.error(str(error))
            return
        state.notice = f"Indexed {result['filename']} · {result['num_pages']} pages"
        st.rerun()


def confirm_delete(report, prefix=""):
    st.warning("Permanently removes the PDF and its search data for everyone using this workspace.")
    copies = identical_copies(report)
    targets = [report]
    if copies and st.checkbox("Also delete identical copies: " + ", ".join(copies),
                              key=f"{prefix}copies_{report}_{copies}"):
        targets.extend(copies)
    label = ", ".join(targets)
    if prefix:
        st.write(label)
        confirmed = True
    else:
        confirmed = st.checkbox(f"Delete {label}", key=f"confirm_{label}")
    st.button("Delete permanently", disabled=not confirmed, key=f"{prefix}delete_{report}",
              on_click=remove_reports, args=(targets, copies))


def remove_reports(targets, copies):
    try:
        with document_lock:
            if len(targets) > 1 and copies != identical_copies(targets[0]):
                raise ValueError("Copies changed. Review the selection again.")
            for target in targets:
                delete_document(target, collection)
    except Exception as error:
        state.notice = f"Deletion incomplete. Check the report and retry. {error}"
    else:
        state.notice = f"Deleted {', '.join(targets)} and its search data."
    finally:
        get_bm25_index.clear()
        state.history = []
        if state.get("reader", {}).get("name") in targets:
            state.pop("reader", None)


@st.dialog("Delete document?")
def delete_popup(name):
    if "notice" in state:
        st.rerun()
    confirm_delete(name, "popup_")


@st.dialog("Download report")
def download(name):
    with pdf_path(PROJECT_ROOT, name).open("rb") as pdf:
        st.download_button("Download " + name, pdf, file_name=name, mime="application/pdf")


with st.sidebar:
    st.markdown('<div class="brand"><span>◈</span>FinDesk</div>', unsafe_allow_html=True)
    if st.button("＋  Upload PDF", type="primary", use_container_width=True):
        upload()
    st.markdown(f"**Reports**　 {len(indexed + saved)}")
    for name in indexed + saved:
        meta = metadata.get(name, {})
        title = meta.get("company") or Path(name).stem
        left, right = st.columns([4, 1])
        left.button(title, key="view_" + name, help=name, use_container_width=True,
                    on_click=open_pdf, args=(name,))
        status = "Ready" if name in indexed else "Not indexed"
        fiscal = f"FY {meta['year']} · " if meta.get("year") else ""
        left.caption(f"{fiscal}{status}")
        with right.popover("⋯", help="Report actions"):
            st.button("View PDF", key="preview_" + name, on_click=open_pdf, args=(name,))
            if name in saved and st.button("Index report", key="index_" + name):
                upload(name)
            if st.button("Download PDF", key="download_" + name):
                download(name)
            if st.button("Delete document", key="remove_" + name):
                delete_popup(name)
    companies = list_indexed_companies(collection)
    if companies:
        st.markdown("**Search companies**")
    selected = [c for c in companies if st.checkbox(c, value=True, key="doc_" + c)]
    with st.expander("Manage files"):
        st.button("Refresh file list")
        category = st.radio("Show", list(groups), format_func=lambda k: f"{k} ({len(groups[k])})")
        if groups[category]:
            report = st.selectbox("Remove document or search data", groups[category],
                                  index=None, placeholder="Select a document", key=category)
            if report:
                confirm_delete(report)
        else:
            st.caption("No documents in this group.")
    with st.expander("Settings"):
        top_k = st.number_input("Number of source chunks", 1, 15, 6)
        verify = st.checkbox("Verify evidence before answering", value=True)
        debug = st.checkbox("Show retrieved evidence")
        if st.button("Clear conversation"):
            state.history = []
            state.pop("reader", None)
            st.rerun()

heading, mode = st.columns([4, 1])
heading.title("Financial Document Assistant")
research = mode.toggle("Research mode", help="Compare companies and calculate across all indexed reports.")
st.divider()


def ask(question):
    index = get_bm25_index()
    if index is None:
        st.warning("Index a report before asking a question.")
        return
    llm = get_llm_or_show_error()
    if llm is None:
        return
    with st.spinner("Searching reports and checking evidence…"):
        kwargs = dict(llm=llm, reranker=get_reranker(), embedding_model=get_embedding_model())
        if research:
            result = run_agent(question, collection, index, **kwargs)
        else:
            result = answer_question(question, collection, index, **kwargs, final_top_k=top_k,
                                     verify_evidence=verify, companies=selected)
    state.history.append((question, result))
    st.rerun()


def history():
    for i, (question, result) in enumerate(state.history):
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            st.markdown("**FinDesk**")
            st.markdown(str(result["answer"]).replace("$", r"\$"))
            chunks = result.get("retrieved_chunks", [])
            for j, source in enumerate(result.get("sources") or []):
                name, page = source["document_name"], int(source["page_number"])
                texts = [c["text"] for c in chunks if c["document_name"] == name and c["page_number"] == page]
                available = name in indexed + saved
                label = f"{name} · Page {page}" + ("" if available else " · PDF unavailable")
                st.button(label, key=f"cite_{i}_{j}", disabled=not available,
                          on_click=open_pdf, args=(name, page, texts), use_container_width=True)
            if result.get("tool_calls"):
                with st.expander("Research steps"):
                    st.write(result["tool_calls"])
            if debug and chunks:
                with st.expander("Retrieved evidence"):
                    st.write(chunks)


def conversation():
    ready = bool(companies if research else selected)
    if research:
        st.caption("Research mode searches all indexed companies.")
    if not state.history:
        message = ("Ask about your reports" if ready else "Select a company" if companies
                   else "Index a saved report" if saved else "Upload your first report")
        hint = ("Open a source to read the original page beside your answer." if ready
                else "Choose a company in the sidebar to start searching." if companies
                else "Preview a report from the sidebar or use its ⋯ menu to index it." if saved
                else "Add a financial PDF to start asking questions.")
        st.markdown(f'''<div class="welcome"><svg width="68" height="68" viewBox="0 0 64 64"
        fill="none" stroke="#61eac1" stroke-width="3" stroke-linejoin="round">
        <path d="M14 8H42L54 20V56H14Z M42 8V21H54 M22 45V36 M32 45V26 M42 45V32"/>
        </svg><strong>{message}</strong><p>{hint}</p></div>''', unsafe_allow_html=True)
        if not companies:
            if saved:
                with st.popover("Select report to index"):
                    for name in saved:
                        if st.button(name, key="start_" + name):
                            upload(name)
            elif st.button("Upload PDF", type="primary"):
                upload()
    if state.history:
        with st.container(height=475, border=False):
            history()


    if ready:
        first, second = st.columns(2)
        if first.button("Revenue growth", use_container_width=True):
            ask("How did revenue change year over year? Cite the figures.")
        if second.button("Operating margins", use_container_width=True):
            ask("What operating margins are reported and how did they change?")
    if question := st.chat_input("Ask about your reports…" if ready else "Select an indexed company first",
                                 disabled=not ready):
        if question.strip():
            ask(question.strip())


if "reader" not in state:
    conversation()
elif state.reader["wide"]:
    viewer(PROJECT_ROOT)
else:
    chat, preview = st.columns([1, 1.16], gap="medium")
    with chat:
        conversation()
    with preview:
        viewer(PROJECT_ROOT)
