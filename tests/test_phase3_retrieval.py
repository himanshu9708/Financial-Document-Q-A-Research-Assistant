"""
tests/test_phase3_retrieval.py

Tests for Phase 3 (embeddings, ChromaDB vector store, BM25, hybrid
retrieval). Run with:
    pytest tests/test_phase3_retrieval.py -v

Requires the real dependencies from requirements.txt (sentence-
transformers, chromadb, rank-bm25) to be installed — these tests use
the real libraries, not stand-ins.
"""

import sys
from pathlib import Path

import pytest

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.retrieval.vector_store import get_chroma_client, get_or_create_collection, index_chunks, semantic_search
from src.retrieval.bm25_retriever import build_bm25_index, bm25_search, save_bm25_index, load_bm25_index
from src.retrieval.hybrid_retriever import hybrid_search, normalize_scores


SAMPLE_CHUNKS = [
    {"chunk_id": "c1", "document_name": "aapl_2024_10k.pdf", "page_number": 1,
     "text": "Apple's total net sales increased to $391.0 billion in fiscal 2024.",
     "company": "AAPL", "year": 2024},
    {"chunk_id": "c2", "document_name": "aapl_2024_10k.pdf", "page_number": 2,
     "text": "iPhone revenue grew due to strong demand across all geographic segments.",
     "company": "AAPL", "year": 2024},
    {"chunk_id": "c3", "document_name": "msft_2024_10k.pdf", "page_number": 1,
     "text": "Microsoft's revenue grew driven by strong Azure cloud demand.",
     "company": "MSFT", "year": 2024},
]


@pytest.fixture(scope="module")
def collection(tmp_path_factory):
    persist_dir = tmp_path_factory.mktemp("chroma_test")
    client = get_chroma_client(str(persist_dir))
    coll = get_or_create_collection(client, collection_name="test_collection")
    index_chunks(coll, SAMPLE_CHUNKS)
    return coll


@pytest.fixture(scope="module")
def bm25_index():
    return build_bm25_index(SAMPLE_CHUNKS)


def test_index_chunks_skips_already_indexed(collection):
    # Re-indexing the same chunks should add 0 new ones (dedup).
    added = index_chunks(collection, SAMPLE_CHUNKS)
    assert added == 0
    assert collection.count() == len(SAMPLE_CHUNKS)


def test_index_chunks_rejects_missing_fields(collection):
    with pytest.raises(ValueError):
        index_chunks(collection, [{"chunk_id": "bad", "text": "no metadata"}])


def test_semantic_search_returns_expected_shape(collection):
    results = semantic_search(collection, "Apple revenue growth", top_k=2)
    assert len(results) == 2
    for r in results:
        assert set(r.keys()) >= {
            "chunk_id", "text", "document_name", "page_number", "company", "year", "score"
        }


def test_bm25_search_finds_exact_number(bm25_index):
    results = bm25_search(bm25_index, "391.0 billion", top_k=5)
    assert results, "expected at least one match"
    assert results[0]["chunk_id"] == "c1"


def test_bm25_search_no_overlap_returns_empty(bm25_index):
    assert bm25_search(bm25_index, "completely_unrelated_zzz_token", top_k=5) == []


def test_bm25_index_save_and_load_roundtrip(bm25_index, tmp_path):
    path = tmp_path / "bm25.pkl"
    save_bm25_index(bm25_index, str(path))
    loaded = load_bm25_index(str(path))
    assert len(loaded.chunks) == len(bm25_index.chunks)


def test_normalize_scores_min_max():
    results = [{"score": 2.0}, {"score": 4.0}, {"score": 6.0}]
    normalized = normalize_scores(results)
    assert normalized[0]["score"] == 0.0
    assert normalized[1]["score"] == 0.5
    assert normalized[2]["score"] == 1.0


def test_normalize_scores_all_equal_does_not_divide_by_zero():
    results = [{"score": 3.0}, {"score": 3.0}]
    normalized = normalize_scores(results)
    assert normalized[0]["score"] == 1.0
    assert normalized[1]["score"] == 1.0


def test_hybrid_search_combines_both_retrievers(collection, bm25_index):
    results = hybrid_search("Apple 391.0 billion revenue", collection, bm25_index, top_k=3)
    assert results
    assert results[0]["chunk_id"] == "c1"
    for r in results:
        assert "semantic_score" in r and "bm25_score" in r


def test_hybrid_search_rejects_empty_query(collection, bm25_index):
    with pytest.raises(ValueError):
        hybrid_search("", collection, bm25_index)


def test_hybrid_search_rejects_zero_total_weight(collection, bm25_index):
    with pytest.raises(ValueError):
        hybrid_search("test", collection, bm25_index, semantic_weight=0, keyword_weight=0)
