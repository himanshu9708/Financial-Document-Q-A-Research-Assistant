"""
tests/test_phase8_streamlit.py

Tests for Phase 8:
    1. The "companies" filter threaded through semantic_search,
       bm25_search, hybrid_search, retrieve_and_rerank, and
       answer_question -- this is what the Streamlit app's "Available
       Documents" checkboxes rely on.
    2. list_indexed_companies(), used to build that checkbox list.
    3. A smoke test for the Streamlit app itself, using Streamlit's
       official AppTest harness (simulates a real run without a browser).

Run with:
    pytest tests/test_phase8_streamlit.py -v
"""

import sys
from pathlib import Path

import pytest

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.retrieval.bm25_retriever import bm25_search, build_bm25_index
from src.retrieval.hybrid_retriever import hybrid_search
from src.retrieval.vector_store import get_chroma_client, get_or_create_collection, index_chunks, list_indexed_companies, semantic_search

SAMPLE_CHUNKS = [
    {"chunk_id": "aapl1", "document_name": "aapl_2024_10k.pdf", "page_number": 31,
     "text": "Apple's total net sales were $391.0 billion in fiscal 2024.",
     "company": "AAPL", "year": 2024},
    {"chunk_id": "msft1", "document_name": "msft_2024_10k.pdf", "page_number": 40,
     "text": "Microsoft's total revenue was $245.1 billion in fiscal 2024.",
     "company": "MSFT", "year": 2024},
]


@pytest.fixture
def indexed_store(tmp_path):
    persist_dir = tmp_path / "chroma_test"
    client = get_chroma_client(str(persist_dir))
    collection = get_or_create_collection(client, collection_name="test_collection")
    index_chunks(collection, SAMPLE_CHUNKS)
    bm25_index = build_bm25_index(SAMPLE_CHUNKS)
    return collection, bm25_index


def test_list_indexed_companies(indexed_store):
    collection, _ = indexed_store
    assert list_indexed_companies(collection) == ["AAPL", "MSFT"]


def test_list_indexed_companies_empty_collection(tmp_path):
    client = get_chroma_client(str(tmp_path / "chroma_empty"))
    collection = get_or_create_collection(client, collection_name="empty")
    assert list_indexed_companies(collection) == []


def test_bm25_search_company_filter(indexed_store):
    _, bm25_index = indexed_store
    results = bm25_search(bm25_index, "total revenue", top_k=10, companies=["AAPL"])
    assert all(r["company"] == "AAPL" for r in results)
    assert any(r["chunk_id"] == "aapl1" for r in results)


def test_bm25_search_no_filter_returns_all_companies(indexed_store):
    _, bm25_index = indexed_store
    results = bm25_search(bm25_index, "total revenue", top_k=10)
    companies = {r["company"] for r in results}
    assert companies == {"AAPL", "MSFT"}


def test_semantic_search_company_filter(indexed_store):
    collection, _ = indexed_store
    results = semantic_search(collection, "What was total revenue?", top_k=10, companies=["MSFT"])
    assert all(r["company"] == "MSFT" for r in results)


def test_hybrid_search_company_filter(indexed_store):
    collection, bm25_index = indexed_store
    results = hybrid_search(
        "total revenue", collection, bm25_index,
        top_k=10, candidate_pool_size=10, companies=["AAPL"],
    )
    assert results
    assert all(r["company"] == "AAPL" for r in results)


def test_hybrid_search_no_filter_returns_both_companies(indexed_store):
    collection, bm25_index = indexed_store
    results = hybrid_search("total revenue", collection, bm25_index, top_k=10, candidate_pool_size=10)
    companies = {r["company"] for r in results}
    assert companies == {"AAPL", "MSFT"}


# ---------------------------------------------------------------------------
# Streamlit app smoke test (uses Streamlit's AppTest harness, no browser)
# ---------------------------------------------------------------------------

def test_streamlit_app_loads_without_error():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file("app/streamlit_app.py")
    at.run(timeout=60)

    assert not at.exception
    assert any("Financial Document Assistant" in t.value for t in at.title)
    # AppTest has no support for introspecting file_uploader widgets (they
    # aren't one of the element types it exposes, disabled or not), so we
    # can only confirm the surrounding section rendered, via its header.
    assert any("Upload PDF" in h.value for h in at.sidebar.header)
