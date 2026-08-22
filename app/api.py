"""
api.py

The FastAPI backend from section 30 of the project spec:

    GET  /            -> health check / basic info
    GET  /documents    -> list currently indexed companies
    POST /upload        -> upload + index a PDF (Phase 9)
    POST /ask            -> ask a question (Phase 5/6's answer_question)

This is a second front door onto the exact same pipeline the
Streamlit app (Phase 8) uses -- no retrieval, prompting, or ingestion
logic is duplicated here, only request/response handling. Per section
30: no authentication, no microservices, no complicated async setup.

Run with:
    uvicorn app.api:app --reload

Configuration (all optional -- sensible defaults match the rest of
the project) is read from environment variables so tests can point
this at a throwaway directory instead of the real knowledge base:
    CHROMA_PERSIST_DIR   (default: <project root>/chroma_db)
    RAW_DIR              (default: data/raw)
    PROCESSED_DIR        (default: data/processed)
    BM25_INDEX_PATH      (default: data/processed/bm25_index.pkl)
"""

import os
import sys
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from pypdf.errors import PdfReadError

from src.embeddings.embedder import load_embedding_model
from src.generation.llm import load_llm
from src.generation.rag_chain import answer_question
from src.ingestion.build_vector_index import DEFAULT_BM25_INDEX_PATH
from src.ingestion.upload_handler import process_uploaded_pdf
from src.reranking.flashrank_reranker import load_reranker
from src.retrieval.bm25_retriever import load_bm25_index
from src.retrieval.vector_store import get_chroma_client, get_or_create_collection, list_indexed_companies

CHROMA_PERSIST_DIR = os.environ.get("CHROMA_PERSIST_DIR", str(PROJECT_ROOT / "chroma_db"))
RAW_DIR = os.environ.get("RAW_DIR", "data/raw")
PROCESSED_DIR = os.environ.get("PROCESSED_DIR", "data/processed")
BM25_INDEX_PATH = os.environ.get("BM25_INDEX_PATH", DEFAULT_BM25_INDEX_PATH)

app = FastAPI(title="Financial Document Q&A & Research Assistant API")

# Loaded once at process startup (a uvicorn worker stays alive across
# requests, unlike a request-scoped script), mirroring Streamlit's
# st.cache_resource pattern from Phase 8.
_collection = get_or_create_collection(get_chroma_client(CHROMA_PERSIST_DIR))
_embedding_model = load_embedding_model()
_reranker = load_reranker()


def _load_bm25_index():
    """
    Reload the BM25 index from disk on every call (not cached at
    startup), since /upload rebuilds and re-saves it -- this is what
    makes a freshly uploaded document searchable without restarting
    the server.
    """
    bm25_path = PROJECT_ROOT / BM25_INDEX_PATH
    if not bm25_path.exists():
        return None
    return load_bm25_index(str(bm25_path))


class AskRequest(BaseModel):
    question: str
    companies: list[str] | None = None
    final_top_k: int = 6
    verify_evidence: bool = True


class Source(BaseModel):
    document_name: str
    page_number: int


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]
    evidence_supported: bool


class UploadResponse(BaseModel):
    filename: str
    company: str
    year: int
    num_pages: int
    num_chunks: int


@app.get("/")
def read_root():
    """Basic health check and a quick look at what's indexed."""
    return {
        "name": "Financial Document Q&A & Research Assistant API",
        "status": "ok",
        "indexed_companies": list_indexed_companies(_collection),
    }


@app.get("/documents")
def get_documents():
    """List the companies currently indexed and searchable."""
    return {"companies": list_indexed_companies(_collection)}


@app.post("/upload", response_model=UploadResponse)
def upload_document(
    file: UploadFile = File(...),
    company: str = Form(...),
    year: int = Form(...),
):
    """
    Upload a PDF, parse/clean/chunk/embed it, and make it immediately
    searchable -- the same pipeline the Streamlit app's upload form uses.
    """
    pdf_bytes = file.file.read()
    try:
        summary = process_uploaded_pdf(
            pdf_bytes, file.filename, company, year, _collection,
            embedding_model=_embedding_model,
            raw_dir=RAW_DIR, processed_dir=PROCESSED_DIR, bm25_index_path=BM25_INDEX_PATH,
        )
    except (ValueError, PdfReadError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    return summary


@app.post("/ask", response_model=AskResponse)
def ask_question(request: AskRequest):
    """Ask a question against the indexed knowledge base."""
    bm25_index = _load_bm25_index()
    if bm25_index is None:
        raise HTTPException(
            status_code=503,
            detail=f"No BM25 index found at {BM25_INDEX_PATH}. "
                   f"Run `python -m src.ingestion.build_vector_index` first, "
                   f"or upload a document via POST /upload.",
        )

    try:
        llm = load_llm()
    except ValueError as error:
        raise HTTPException(status_code=500, detail=str(error)) from error

    result = answer_question(
        request.question, _collection, bm25_index,
        llm=llm, reranker=_reranker, embedding_model=_embedding_model,
        final_top_k=request.final_top_k, verify_evidence=request.verify_evidence,
        companies=request.companies,
    )

    return {
        "answer": result["answer"],
        "sources": result["sources"],
        "evidence_supported": result["evidence_supported"],
    }
