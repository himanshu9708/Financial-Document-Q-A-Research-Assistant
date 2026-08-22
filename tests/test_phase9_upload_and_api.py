"""
tests/test_phase9_upload_and_api.py

Tests for Phase 9: the upload pipeline (src/ingestion/upload_handler.py)
and the FastAPI backend (app/api.py).

Upload-handler tests monkeypatch parse_pdf() to avoid needing a real
binary PDF fixture -- Phase 2's own tests already cover real PDF text
extraction, so this suite focuses on Phase 9's own orchestration logic
(filename sanitization, saving to disk, chunking, indexing, and the
BM25 rebuild), all pointed at tmp_path so nothing touches the real
data/raw, data/processed, or chroma_db used by the actual app.

The FastAPI tests set CHROMA_PERSIST_DIR / RAW_DIR / PROCESSED_DIR /
BM25_INDEX_PATH environment variables to tmp_path locations *before*
importing app.api (module-level code there reads them once, at import
time), so these tests never touch the real knowledge base either.

Run with:
    pytest tests/test_phase9_upload_and_api.py -v
"""

import importlib
import sys
from pathlib import Path

import pytest
from pypdf.errors import PdfReadError

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.ingestion import upload_handler
from src.ingestion.upload_handler import _sanitize_filename, _unique_path, process_uploaded_pdf
from src.retrieval.bm25_retriever import bm25_search, load_bm25_index
from src.retrieval.vector_store import get_chroma_client, get_or_create_collection, semantic_search


FAKE_PAGES = [
    {"document_name": "placeholder.pdf", "page_number": 1,
     "text": "NVIDIA's total revenue was $60.9 billion in fiscal 2024."},
    {"document_name": "placeholder.pdf", "page_number": 2,
     "text": "Data center revenue grew significantly year over year."},
]


# ---------------------------------------------------------------------------
# _sanitize_filename / _unique_path
# ---------------------------------------------------------------------------

def test_sanitize_filename_strips_directory_components():
    assert _sanitize_filename("../../etc/passwd") == "passwd"
    assert _sanitize_filename("/absolute/path/report.pdf") == "report.pdf"


def test_sanitize_filename_replaces_special_characters():
    assert _sanitize_filename("NVDA 10-K (2024)!.pdf") == "NVDA_10-K__2024__.pdf"


def test_unique_path_avoids_collision(tmp_path):
    existing = tmp_path / "report.pdf"
    existing.write_text("existing file")

    result = _unique_path(tmp_path, "report.pdf")
    assert result == tmp_path / "report_1.pdf"
    assert not result.exists()


def test_unique_path_returns_original_when_no_collision(tmp_path):
    result = _unique_path(tmp_path, "new_report.pdf")
    assert result == tmp_path / "new_report.pdf"


# ---------------------------------------------------------------------------
# process_uploaded_pdf -- validation errors (no parsing needed)
# ---------------------------------------------------------------------------

def test_process_uploaded_pdf_rejects_empty_bytes():
    with pytest.raises(ValueError, match="empty"):
        process_uploaded_pdf(b"", "report.pdf", "NVDA", 2024, collection=None)


def test_process_uploaded_pdf_rejects_missing_company():
    with pytest.raises(ValueError, match="company"):
        process_uploaded_pdf(b"%PDF-fake", "report.pdf", "", 2024, collection=None)


def test_process_uploaded_pdf_rejects_missing_year():
    with pytest.raises(ValueError, match="year"):
        process_uploaded_pdf(b"%PDF-fake", "report.pdf", "NVDA", 0, collection=None)


# ---------------------------------------------------------------------------
# process_uploaded_pdf -- full orchestration, with parse_pdf mocked out
# ---------------------------------------------------------------------------

@pytest.fixture
def indexed_collection(tmp_path):
    client = get_chroma_client(str(tmp_path / "chroma_test"))
    return get_or_create_collection(client, collection_name="test_collection")


def test_process_uploaded_pdf_happy_path(tmp_path, monkeypatch, indexed_collection):
    monkeypatch.setattr(upload_handler, "parse_pdf", lambda path: FAKE_PAGES)

    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    bm25_path = tmp_path / "processed" / "bm25_index.pkl"

    summary = process_uploaded_pdf(
        b"%PDF-fake-bytes", "NVDA 10-K 2024.pdf", "nvda", 2024,
        indexed_collection,
        raw_dir=str(raw_dir),
        processed_dir=str(processed_dir),
        bm25_index_path=str(bm25_path),
    )

    assert summary["company"] == "NVDA"
    assert summary["year"] == 2024
    assert summary["num_pages"] == 2
    assert summary["num_chunks"] >= 1
    assert summary["filename"].endswith(".pdf")

    # The PDF was actually saved to disk.
    saved_pdf = raw_dir / summary["filename"]
    assert saved_pdf.exists()

    # A chunk JSON file was written, matching Phase 2's convention.
    chunk_files = list(processed_dir.glob("*_chunks.json"))
    assert len(chunk_files) == 1

    # The chunks are now searchable via both semantic and BM25 search.
    semantic_results = semantic_search(indexed_collection, "What was NVIDIA's revenue?", top_k=5)
    assert any("60.9 billion" in r["text"] for r in semantic_results)

    bm25_index = load_bm25_index(str(bm25_path))
    bm25_results = bm25_search(bm25_index, "NVIDIA revenue", top_k=5)
    assert any("60.9 billion" in r["text"] for r in bm25_results)


def test_process_uploaded_pdf_propagates_pdf_read_error_and_cleans_up(tmp_path, monkeypatch, indexed_collection):
    def _raise_pdf_error(path):
        raise PdfReadError("not a real PDF")

    monkeypatch.setattr(upload_handler, "parse_pdf", _raise_pdf_error)

    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"

    with pytest.raises(PdfReadError):
        process_uploaded_pdf(
            b"not actually a pdf", "bad.pdf", "NVDA", 2024, indexed_collection,
            raw_dir=str(raw_dir), processed_dir=str(processed_dir),
        )

    # The unusable file should not be left behind.
    assert list(raw_dir.glob("*.pdf")) == []


def test_process_uploaded_pdf_no_extractable_text_produces_zero_chunks(tmp_path, monkeypatch, indexed_collection):
    blank_pages = [{"document_name": "blank.pdf", "page_number": 1, "text": ""}]
    monkeypatch.setattr(upload_handler, "parse_pdf", lambda path: blank_pages)

    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"

    summary = process_uploaded_pdf(
        b"%PDF-fake", "blank.pdf", "NVDA", 2024, indexed_collection,
        raw_dir=str(raw_dir), processed_dir=str(processed_dir),
    )

    assert summary["num_chunks"] == 0


# ---------------------------------------------------------------------------
# FastAPI app -- sandboxed to tmp_path via env vars set before import
# ---------------------------------------------------------------------------

@pytest.fixture
def api_client(tmp_path, monkeypatch):
    monkeypatch.setenv("CHROMA_PERSIST_DIR", str(tmp_path / "chroma_db"))
    monkeypatch.setenv("RAW_DIR", str(tmp_path / "raw"))
    monkeypatch.setenv("PROCESSED_DIR", str(tmp_path / "processed"))
    monkeypatch.setenv("BM25_INDEX_PATH", str(tmp_path / "processed" / "bm25_index.pkl"))

    sys.modules.pop("app.api", None)  # force a fresh import with the env vars above
    api_module = importlib.import_module("app.api")

    from fastapi.testclient import TestClient
    return TestClient(api_module.app), api_module


def test_root_endpoint(api_client):
    client, _ = api_client
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["indexed_companies"] == []


def test_documents_endpoint_empty(api_client):
    client, _ = api_client
    response = client.get("/documents")
    assert response.status_code == 200
    assert response.json() == {"companies": []}


def test_ask_endpoint_returns_503_without_bm25_index(api_client):
    client, _ = api_client
    response = client.post("/ask", json={"question": "What was revenue?"})
    assert response.status_code == 503


def test_upload_then_documents_and_ask(api_client, monkeypatch):
    client, api_module = api_client
    monkeypatch.setattr(
        "src.ingestion.upload_handler.parse_pdf",
        lambda path: [{"document_name": "x.pdf", "page_number": 1,
                        "text": "NVIDIA's total revenue was $60.9 billion in fiscal 2024."}],
    )

    response = client.post(
        "/upload",
        files={"file": ("nvda.pdf", b"%PDF-fake", "application/pdf")},
        data={"company": "NVDA", "year": "2024"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["company"] == "NVDA"
    assert body["num_chunks"] >= 1

    documents_response = client.get("/documents")
    assert documents_response.json() == {"companies": ["NVDA"]}

    # /ask needs a real Groq call, so only assert it gets past the
    # "no BM25 index" check now that an upload has created one.
    ask_response = client.post("/ask", json={"question": "What was NVIDIA's revenue?"})
    assert ask_response.status_code != 503


def test_upload_rejects_missing_company(api_client):
    client, _ = api_client
    response = client.post(
        "/upload",
        files={"file": ("nvda.pdf", b"%PDF-fake", "application/pdf")},
        data={"company": "", "year": "2024"},
    )
    assert response.status_code == 400
