"""
tests/test_phase6_tools_and_agent.py

Tests for Phase 6: the safe calculator, the three LangChain tools,
the evidence-verification stage, and the agent.

Tool functions and the calculator are pure/local, so they're tested
directly. The agent itself needs a real tool-calling-capable LLM
(FakeListChatModel doesn't emit tool calls), so
test_run_agent_with_real_groq is an integration test, skipped unless
GROQ_API_KEY is set -- same pattern as Phase 5's real-Groq test.

Run with:
    pytest tests/test_phase6_tools_and_agent.py -v
"""

import os
import sys
from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.agents.agent import run_agent
from src.agents.tools import _parse_compare_input, create_tools
from src.generation.calculator import calculate_growth_rate, safe_calculate
from src.generation.verification import UNSUPPORTED_ANSWER_MESSAGE, is_answer_supported
from src.retrieval.bm25_retriever import build_bm25_index
from src.retrieval.vector_store import get_chroma_client, get_or_create_collection, index_chunks


SAMPLE_CHUNKS = [
    {"chunk_id": "aapl1", "document_name": "aapl_2024_10k.pdf", "page_number": 31,
     "text": "Apple's total net sales were $391.0 billion in fiscal 2024.",
     "company": "AAPL", "year": 2024},
    {"chunk_id": "msft1", "document_name": "msft_2024_10k.pdf", "page_number": 40,
     "text": "Microsoft's total revenue was $245.1 billion in fiscal 2024.",
     "company": "MSFT", "year": 2024},
]


# ---------------------------------------------------------------------------
# calculator.py
# ---------------------------------------------------------------------------

def test_safe_calculate_basic_arithmetic():
    assert safe_calculate("2 + 3") == 5
    assert safe_calculate("(120 - 100) / 100") == pytest.approx(0.2)
    assert safe_calculate("2 ** 3") == 8
    assert safe_calculate("-5 + 2") == -3


def test_safe_calculate_rejects_empty_expression():
    with pytest.raises(ValueError):
        safe_calculate("")


def test_safe_calculate_rejects_non_arithmetic():
    with pytest.raises(ValueError):
        safe_calculate("__import__('os').system('echo hi')")
    with pytest.raises(ValueError):
        safe_calculate("open('file.txt')")
    with pytest.raises(ValueError):
        safe_calculate("some_variable + 1")


def test_safe_calculate_rejects_invalid_syntax():
    with pytest.raises(ValueError):
        safe_calculate("2 + * 3")


def test_safe_calculate_raises_on_division_by_zero():
    with pytest.raises(ZeroDivisionError):
        safe_calculate("1 / 0")


def test_calculate_growth_rate():
    assert calculate_growth_rate(120, 100) == pytest.approx(0.2)
    assert calculate_growth_rate(90, 100) == pytest.approx(-0.1)


def test_calculate_growth_rate_raises_on_zero_previous():
    with pytest.raises(ZeroDivisionError):
        calculate_growth_rate(120, 0)


# ---------------------------------------------------------------------------
# tools.py — _parse_compare_input
# ---------------------------------------------------------------------------

def test_parse_compare_input_vs_format():
    companies, topic = _parse_compare_input("Apple vs Microsoft: revenue growth")
    assert companies == ["Apple", "Microsoft"]
    assert topic == "revenue growth"


def test_parse_compare_input_comma_format_no_topic():
    companies, topic = _parse_compare_input("Apple, Microsoft")
    assert companies == ["Apple", "Microsoft"]
    assert topic == ""


def test_parse_compare_input_single_company_falls_back():
    companies, topic = _parse_compare_input("Apple revenue")
    assert companies == ["Apple revenue"]


# ---------------------------------------------------------------------------
# tools.py — the tools themselves (LangChain tools, called via .invoke())
# ---------------------------------------------------------------------------

@pytest.fixture
def indexed_store(tmp_path):
    persist_dir = tmp_path / "chroma_test"
    client = get_chroma_client(str(persist_dir))
    collection = get_or_create_collection(client, collection_name="test_collection")
    index_chunks(collection, SAMPLE_CHUNKS)
    bm25_index = build_bm25_index(SAMPLE_CHUNKS)
    return collection, bm25_index


def test_search_documents_tool_finds_relevant_chunk(indexed_store):
    collection, bm25_index = indexed_store
    search_documents, _, _ = create_tools(collection, bm25_index, top_k=2)
    output = search_documents.invoke({"query": "What was Apple's revenue?"})
    assert "391.0 billion" in output
    assert "aapl_2024_10k.pdf" in output


def test_compare_documents_tool_returns_both_companies(indexed_store):
    collection, bm25_index = indexed_store
    _, compare_documents, _ = create_tools(collection, bm25_index, top_k=2)
    output = compare_documents.invoke({"input": "Apple vs Microsoft: total revenue"})
    assert "=== Apple ===" in output
    assert "=== Microsoft ===" in output
    assert "391.0 billion" in output
    assert "245.1 billion" in output


def test_calculator_tool_computes_expression(indexed_store):
    collection, bm25_index = indexed_store
    _, _, calculator = create_tools(collection, bm25_index)
    output = calculator.invoke({"expression": "(391.0 - 383.3) / 383.3"})
    assert output.startswith("0.0")


def test_calculator_tool_reports_error_without_raising(indexed_store):
    collection, bm25_index = indexed_store
    _, _, calculator = create_tools(collection, bm25_index)
    output = calculator.invoke({"expression": "1 / 0"})
    assert "Could not calculate" in output


# ---------------------------------------------------------------------------
# verification.py
# ---------------------------------------------------------------------------

def test_is_answer_supported_true_for_yes():
    fake_llm = FakeListChatModel(responses=["YES"])
    assert is_answer_supported("Apple's revenue was $391.0 billion.", "context here", llm=fake_llm) is True


def test_is_answer_supported_false_for_no():
    fake_llm = FakeListChatModel(responses=["NO"])
    assert is_answer_supported("Apple's revenue was $999 billion.", "context here", llm=fake_llm) is False


def test_unsupported_answer_message_is_distinct_from_no_evidence_message():
    from src.generation.rag_chain import NO_EVIDENCE_MESSAGE
    assert UNSUPPORTED_ANSWER_MESSAGE != NO_EVIDENCE_MESSAGE


# ---------------------------------------------------------------------------
# agent.py — integration only (needs a real tool-calling LLM)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not os.environ.get("GROQ_API_KEY"), reason="GROQ_API_KEY not set")
def test_run_agent_with_real_groq(indexed_store):
    collection, bm25_index = indexed_store
    result = run_agent("Compare Apple's and Microsoft's total revenue.", collection, bm25_index)
    assert result["answer"]
    assert result["tool_calls"]
    print("\nANSWER:")
    print("\nANSWER:")
    print(result["answer"])

    print("\nTOOL CALLS:")
    print(result["tool_calls"])

    print("\nFULL RESULT:")
    print(result)
