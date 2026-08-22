"""
tests/test_phase4_reranking.py

Tests for Phase 4 (FlashRank reranking + the hybrid+rerank pipeline).
Run with:
    pytest tests/test_phase4_reranking.py -v

Requires flashrank (from requirements.txt) to be installed. The first
run downloads the reranker model's weights, so it needs internet
access once; after that, the model is cached in flashrank_cache/ and
tests run offline.
"""

import sys
from pathlib import Path

import pytest

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.reranking.flashrank_reranker import load_reranker, rerank_chunks
from src.reranking.pipeline import retrieve_and_rerank
from src.retrieval.bm25_retriever import build_bm25_index
from src.retrieval.vector_store import get_chroma_client, get_or_create_collection, index_chunks


SAMPLE_CHUNKS = [
    {"chunk_id": "c1", "document_name": "aapl_2024_10k.pdf", "page_number": 1,
     "text": "Apple's total net sales increased to $391.0 billion in fiscal 2024, "
             "up from the prior year, driven by strong iPhone and Services performance.",
     "company": "AAPL", "year": 2024, "score": 0.5},
    {"chunk_id": "c2", "document_name": "aapl_2024_10k.pdf", "page_number": 2,
     "text": "The Board of Directors declared a quarterly cash dividend during the fiscal year.",
     "company": "AAPL", "year": 2024, "score": 0.5},
    {"chunk_id": "c3", "document_name": "msft_2024_10k.pdf", "page_number": 1,
     "text": "Microsoft's revenue grew driven by strong Azure cloud demand and AI services.",
     "company": "MSFT", "year": 2024, "score": 0.5},
]


@pytest.fixture(scope="module")
def ranker():
    return load_reranker()


def test_rerank_chunks_reorders_by_relevance(ranker):
    # "Apple revenue" should pull c1 (directly about Apple's revenue)
    # above c2 (Apple, but about dividends, not revenue).
    results = rerank_chunks("What was Apple's total revenue?", SAMPLE_CHUNKS, ranker=ranker, top_k=3)
    assert len(results) == 3
    assert results[0]["chunk_id"] == "c1"


def test_rerank_chunks_returns_expected_shape(ranker):
    results = rerank_chunks("Apple revenue", SAMPLE_CHUNKS, ranker=ranker, top_k=2)
    assert len(results) == 2
    for r in results:
        assert set(r.keys()) >= {
            "chunk_id", "text", "document_name", "page_number",
            "company", "year", "score", "hybrid_score", "rerank_score",
        }
        assert r["score"] == r["rerank_score"]


def test_rerank_chunks_respects_top_k(ranker):
    results = rerank_chunks("Apple revenue", SAMPLE_CHUNKS, ranker=ranker, top_k=1)
    assert len(results) == 1


def test_rerank_chunks_empty_list_returns_empty(ranker):
    assert rerank_chunks("anything", [], ranker=ranker) == []


def test_rerank_chunks_rejects_empty_query(ranker):
    with pytest.raises(ValueError):
        rerank_chunks("", SAMPLE_CHUNKS, ranker=ranker)


def test_rerank_chunks_rejects_missing_fields(ranker):
    with pytest.raises(ValueError):
        rerank_chunks("query", [{"chunk_id": "bad"}], ranker=ranker)


def test_retrieve_and_rerank_end_to_end(ranker, tmp_path):
    persist_dir = tmp_path / "chroma_test"
    client = get_chroma_client(str(persist_dir))
    collection = get_or_create_collection(client, collection_name="test_collection")
    index_chunks(collection, SAMPLE_CHUNKS)
    bm25_index = build_bm25_index(SAMPLE_CHUNKS)

    results = retrieve_and_rerank(
        "What was Apple's total revenue?",
        collection,
        bm25_index,
        reranker=ranker,
        candidate_pool_size=10,
        final_top_k=2,
    )

    assert len(results) == 2
    assert results[0]["chunk_id"] == "c1"
    assert results[0]["document_name"] == "aapl_2024_10k.pdf"
