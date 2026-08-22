"""
tests/test_phase7_evaluation.py

Tests for Phase 7: retrieval metrics, the FinQA-based retrieval
comparison harness, the FinQA loader, and RAGAS evaluation.

retrieval_metrics.py is pure Python (no deps beyond the standard
library), so it's tested directly with hand-built ranked lists.
evaluate_retrieval_methods() is tested against a small synthetic
"FinQA-shaped" example so it doesn't depend on network access. The
real FinQA download (finqa_loader) and RAGAS (needs a real Groq call)
are exercised in skip-marked integration tests.

Run with:
    pytest tests/test_phase7_evaluation.py -v
"""

import os
import sys
from pathlib import Path

import pytest

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.evaluation.retrieval_eval import (
    build_finqa_chunks,
    evaluate_retrieval_methods,
    format_comparison_table,
    match_gold_facts_to_chunks,
)
from src.evaluation.retrieval_metrics import evaluate_retrieval, precision_at_k, reciprocal_rank, recall_at_k


# ---------------------------------------------------------------------------
# retrieval_metrics.py — pure functions, no dependencies
# ---------------------------------------------------------------------------

def test_recall_at_k_finds_all_relevant():
    assert recall_at_k(["a", "b", "c"], {"a", "c"}, k=3) == 1.0


def test_recall_at_k_partial():
    assert recall_at_k(["a", "b", "c"], {"a", "z"}, k=3) == pytest.approx(0.5)


def test_recall_at_k_respects_k():
    # "z" is relevant but only appears at rank 4, past k=3.
    assert recall_at_k(["a", "b", "c", "z"], {"z"}, k=3) == 0.0


def test_recall_at_k_empty_relevant_set_returns_zero():
    assert recall_at_k(["a", "b"], set(), k=5) == 0.0


def test_precision_at_k_basic():
    assert precision_at_k(["a", "b", "c"], {"a", "c"}, k=3) == pytest.approx(2 / 3)


def test_precision_at_k_empty_retrieved_returns_zero():
    assert precision_at_k([], {"a"}, k=5) == 0.0


def test_reciprocal_rank_first_hit_at_rank_one():
    assert reciprocal_rank(["a", "b"], {"a"}) == 1.0


def test_reciprocal_rank_first_hit_at_rank_two():
    assert reciprocal_rank(["b", "a"], {"a"}) == pytest.approx(0.5)


def test_reciprocal_rank_no_hit_returns_zero():
    assert reciprocal_rank(["b", "c"], {"a"}) == 0.0


def test_evaluate_retrieval_averages_across_queries():
    per_query = [
        {"retrieved_ids": ["a", "b"], "relevant_ids": {"a"}},   # recall=1, precision=0.5, rr=1.0
        {"retrieved_ids": ["b", "c"], "relevant_ids": {"a"}},   # recall=0, precision=0.0, rr=0.0
    ]
    result = evaluate_retrieval(per_query, k=2)
    assert result["recall@2"] == pytest.approx(0.5)
    assert result["precision@2"] == pytest.approx(0.25)
    assert result["mrr"] == pytest.approx(0.5)
    assert result["num_queries"] == 2


def test_evaluate_retrieval_empty_input():
    result = evaluate_retrieval([], k=5)
    assert result["num_queries"] == 0
    assert result["recall@5"] == 0.0


# ---------------------------------------------------------------------------
# retrieval_eval.py — chunk building / gold matching (no network)
# ---------------------------------------------------------------------------

SYNTHETIC_EXAMPLE = {
    "id": "TEST/2024/report.pdf-1",
    "question": "What was total revenue in fiscal 2024?",
    "answer": "$100 billion",
    "gold_facts": ["total revenue was $100 billion in fiscal 2024"],
    "document_sentences": [
        "The company operates in three business segments.",
        "Total revenue was $100 billion in fiscal 2024, up from $90 billion.",
        "Operating expenses increased due to higher headcount.",
    ],
}


def test_build_finqa_chunks_shape():
    chunks = build_finqa_chunks(SYNTHETIC_EXAMPLE)
    assert len(chunks) == 3
    assert chunks[1]["text"] == "Total revenue was $100 billion in fiscal 2024, up from $90 billion."
    assert chunks[1]["chunk_id"] == "TEST/2024/report.pdf-1__s1"
    assert all(c["document_name"] == "TEST/2024/report.pdf-1" for c in chunks)


def test_match_gold_facts_to_chunks_finds_the_right_chunk():
    chunks = build_finqa_chunks(SYNTHETIC_EXAMPLE)
    relevant_ids = match_gold_facts_to_chunks(chunks, SYNTHETIC_EXAMPLE["gold_facts"])
    assert relevant_ids == {"TEST/2024/report.pdf-1__s1"}


def test_match_gold_facts_to_chunks_returns_empty_when_unmatched():
    chunks = build_finqa_chunks(SYNTHETIC_EXAMPLE)
    relevant_ids = match_gold_facts_to_chunks(chunks, ["something completely unrelated to any sentence"])
    assert relevant_ids == set()


# ---------------------------------------------------------------------------
# retrieval_eval.py — the full comparison harness (real embeddings/BM25/
# FlashRank, but a synthetic "FinQA-shaped" example, so no network needed)
# ---------------------------------------------------------------------------

def test_evaluate_retrieval_methods_end_to_end():
    summary = evaluate_retrieval_methods([SYNTHETIC_EXAMPLE], k=3)

    assert summary["num_examples_used"] == 1
    assert summary["num_examples_skipped"] == 0
    for method in ("semantic", "bm25", "hybrid", "hybrid_rerank"):
        assert method in summary
        assert summary[method]["num_queries"] == 1
        # The gold sentence contains the exact phrase from the question
        # ("total revenue", "fiscal 2024"), so every method should find it.
        assert summary[method]["recall@3"] == 1.0


def test_evaluate_retrieval_methods_skips_unmatchable_examples():
    unmatchable = dict(SYNTHETIC_EXAMPLE)
    unmatchable["gold_facts"] = ["nothing here matches any sentence at all"]

    summary = evaluate_retrieval_methods([unmatchable], k=3)

    assert summary["num_examples_used"] == 0
    assert summary["num_examples_skipped"] == 1


def test_format_comparison_table_includes_all_methods_and_note():
    summary = evaluate_retrieval_methods([SYNTHETIC_EXAMPLE], k=3)
    table = format_comparison_table(summary, k=3)
    assert "Semantic Retrieval" in table
    assert "BM25" in table
    assert "Hybrid Retrieval" in table
    assert "Hybrid + FlashRank" in table
    assert "1 examples used" in table


# ---------------------------------------------------------------------------
# finqa_loader.py — real download, integration only
# ---------------------------------------------------------------------------

def test_load_finqa_examples_real_download():
    from src.evaluation.finqa_loader import load_finqa_examples

    try:
        examples = load_finqa_examples(split="validation", n=3, seed=1)
    except RuntimeError:
        pytest.skip("FinQA dataset could not be downloaded (no network access in this environment).")

    assert len(examples) == 3
    for example in examples:
        assert example["question"]
        assert example["document_sentences"]
        assert "id" in example


# ---------------------------------------------------------------------------
# ragas_eval.py — integration only (real Groq call + HF embeddings download)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not os.environ.get("GROQ_API_KEY"), reason="GROQ_API_KEY not set")
def test_ragas_evaluation_with_real_groq(tmp_path):
    from src.evaluation.ragas_eval import build_ragas_dataset, run_ragas_evaluation
    from src.retrieval.bm25_retriever import build_bm25_index
    from src.retrieval.vector_store import get_chroma_client, get_or_create_collection, index_chunks

    chunks = [
        {"chunk_id": "c1", "document_name": "aapl_2024_10k.pdf", "page_number": 31,
         "text": "Apple's total net sales were $391.0 billion in fiscal 2024.",
         "company": "AAPL", "year": 2024},
    ]
    client = get_chroma_client(str(tmp_path / "chroma_test"))
    collection = get_or_create_collection(client, collection_name="test_collection")
    index_chunks(collection, chunks)
    bm25_index = build_bm25_index(chunks)

    examples = [{"question": "What was Apple's total revenue in fiscal 2024?", "answer": "$391.0 billion"}]
    dataset = build_ragas_dataset(examples, collection, bm25_index)
    assert len(dataset) == 1

    result = run_ragas_evaluation(dataset)
    scores = result.to_pandas()
    assert "faithfulness" in scores.columns
