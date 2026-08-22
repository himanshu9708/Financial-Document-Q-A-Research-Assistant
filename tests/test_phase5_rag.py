"""
tests/test_phase5_rag.py

Tests for Phase 5 (LangChain RAG chain: prompt + retrieval + LLM).

Most of these tests use LangChain's built-in FakeListChatModel instead
of a real Groq call, so they run without a GROQ_API_KEY or network
access — same reasoning as Phase 4's tests using the real (but local,
offline-after-first-download) FlashRank model instead of a stand-in.

One integration test (test_answer_question_with_real_groq) exercises
the real Groq API and is skipped unless GROQ_API_KEY is set, so CI/
sandboxes without a key still pass the rest of the suite. Run with:
    pytest tests/test_phase5_rag.py -v
"""

import os
import sys
from pathlib import Path
from dotenv import load_dotenv


load_dotenv()

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.generation.rag_chain import (
    NO_EVIDENCE_MESSAGE,
    answer_question,
    build_rag_chain,
    format_answer_display,
    format_context,
    format_sources,
)
from src.retrieval.bm25_retriever import build_bm25_index
from src.retrieval.vector_store import get_chroma_client, get_or_create_collection, index_chunks
from src.reranking.flashrank_reranker import load_reranker


SAMPLE_CHUNKS = [
    {"chunk_id": "c1", "document_name": "aapl_2024_10k.pdf", "page_number": 31,
     "text": "Apple's total net sales increased to $391.0 billion in fiscal 2024.",
     "company": "AAPL", "year": 2024, "score": 0.9, "semantic_score": 0.9, "bm25_score": 0.8,
     "rerank_score": 0.95, "hybrid_score": 0.85},
    {"chunk_id": "c2", "document_name": "aapl_2024_10k.pdf", "page_number": 31,
     "text": "This growth was primarily driven by strong iPhone and Services revenue.",
     "company": "AAPL", "year": 2024, "score": 0.7, "semantic_score": 0.7, "bm25_score": 0.5,
     "rerank_score": 0.80, "hybrid_score": 0.65},
    {"chunk_id": "c3", "document_name": "aapl_2024_10k.pdf", "page_number": 34,
     "text": "Services revenue grew 13% year over year.",
     "company": "AAPL", "year": 2024, "score": 0.6, "semantic_score": 0.6, "bm25_score": 0.4,
     "rerank_score": 0.70, "hybrid_score": 0.55},
]


def test_format_context_labels_each_chunk_with_its_source():
    context = format_context(SAMPLE_CHUNKS)
    assert "[Source 1: aapl_2024_10k.pdf, page 31]" in context
    assert "[Source 3: aapl_2024_10k.pdf, page 34]" in context
    assert "$391.0 billion" in context


def test_format_sources_deduplicates_same_page():
    # c1 and c2 are both on page 31 -> should collapse into one source.
    sources = format_sources(SAMPLE_CHUNKS)
    assert sources == [
        {"document_name": "aapl_2024_10k.pdf", "page_number": 31},
        {"document_name": "aapl_2024_10k.pdf", "page_number": 34},
    ]


def test_format_answer_display_includes_answer_and_sources():
    result = {
        "answer": "Apple's revenue was $391.0 billion.",
        "sources": [{"document_name": "aapl_2024_10k.pdf", "page_number": 31}],
        "retrieved_chunks": SAMPLE_CHUNKS,
        "context_sent_to_llm": "...",
    }
    display = format_answer_display(result)
    assert "Answer" in display
    assert "$391.0 billion" in display
    assert "Sources" in display
    assert "aapl_2024_10k.pdf — Page 31" in display


def test_format_answer_display_omits_sources_section_when_empty():
    result = {"answer": NO_EVIDENCE_MESSAGE, "sources": [], "retrieved_chunks": [], "context_sent_to_llm": ""}
    display = format_answer_display(result)
    assert "Sources" not in display


def test_build_rag_chain_returns_answer_text_with_fake_llm():
    fake_llm = FakeListChatModel(responses=["Apple's net sales were $391.0 billion in fiscal 2024."])
    chain = build_rag_chain(fake_llm)
    answer = chain.invoke({"context": format_context(SAMPLE_CHUNKS), "question": "What was Apple's revenue?"})
    assert "391.0 billion" in answer


def test_answer_question_end_to_end_with_fake_llm(tmp_path):
    persist_dir = tmp_path / "chroma_test"
    client = get_chroma_client(str(persist_dir))
    collection = get_or_create_collection(client, collection_name="test_collection")
    index_chunks(collection, [{k: v for k, v in c.items() if k in
                                {"chunk_id", "document_name", "page_number", "text", "company", "year"}}
                               for c in SAMPLE_CHUNKS])
    bm25_index = build_bm25_index(SAMPLE_CHUNKS)
    reranker = load_reranker()
    fake_llm = FakeListChatModel(responses=["Apple's net sales were $391.0 billion in fiscal 2024.","YES"])

    result = answer_question(
        "What was Apple's total revenue?",
        collection,
        bm25_index,
        llm=fake_llm,
        reranker=reranker,
        candidate_pool_size=10,
        final_top_k=2,
    )

    assert "391.0 billion" in result["answer"]
    assert result["sources"]
    assert all(s["document_name"] == "aapl_2024_10k.pdf" for s in result["sources"])
    assert result["retrieved_chunks"]
    assert "[Source 1:" in result["context_sent_to_llm"]


def test_answer_question_returns_no_evidence_without_calling_llm(
    monkeypatch,
    tmp_path,
):
    persist_dir = tmp_path / "chroma_test"

    client = get_chroma_client(str(persist_dir))

    collection = get_or_create_collection(
        client,
        collection_name="test_collection",
    )

    bm25_index = build_bm25_index(SAMPLE_CHUNKS)

    # Force retrieval to return no evidence.
    monkeypatch.setattr(
        "src.generation.rag_chain.retrieve_and_rerank",
        lambda *args, **kwargs: [],
    )

    # This LLM raises an error if answer_question() tries to call it.
    class LLMShouldNotBeCalled:
        def invoke(self, *args, **kwargs):
            raise AssertionError(
                "LLM should not be called when there is no retrieved evidence."
            )

    fake_llm = LLMShouldNotBeCalled()

    result = answer_question(
        "irrelevant question",
        collection,
        bm25_index,
        llm=fake_llm,
    )

    assert result["answer"] == NO_EVIDENCE_MESSAGE
    assert result["sources"] == []


@pytest.mark.skipif(
    not os.environ.get("GROQ_API_KEY"),
    reason="GROQ_API_KEY not set",
)
def test_answer_question_with_real_groq(tmp_path):
    """Integration test using the real Groq API."""

    persist_dir = tmp_path / "chroma_test"

    client = get_chroma_client(str(persist_dir))

    collection = get_or_create_collection(
        client,
        collection_name="test_collection",
    )

    chunks_to_index = [
        {
            k: v
            for k, v in chunk.items()
            if k in {
                "chunk_id",
                "document_name",
                "page_number",
                "text",
                "company",
                "year",
            }
        }
        for chunk in SAMPLE_CHUNKS
    ]

    index_chunks(collection, chunks_to_index)

    bm25_index = build_bm25_index(SAMPLE_CHUNKS)

    result = answer_question(
        "What was Apple's total revenue in fiscal 2024?",
        collection,
        bm25_index,
    )

    assert "391" in result["answer"]
    assert result["sources"]