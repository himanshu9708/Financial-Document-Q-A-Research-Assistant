"""
retrieval_eval.py

Compares the four retrieval methods from section 25/27 of the project
spec -- Semantic, BM25, Hybrid, Hybrid + FlashRank -- using FinQA
questions as the evaluation queries.

The tricky part: FinQA's gold evidence (gold_inds) is scoped to that
one question's own report, not our project's 5-company knowledge
base. So for each FinQA example we build a small, throwaway index out
of just that example's own report text (build_finqa_chunks), run each
retrieval method against it, and check whether the retrieved chunks
include the ones the gold evidence maps to. This mirrors exactly how
the original FinQA paper evaluates retrievers -- against each report's
own facts, not a shared corpus.

Because this reuses the project's actual retrieval functions
(semantic_search, bm25_search, hybrid_search, retrieve_and_rerank)
rather than reimplementing them, the numbers this produces describe
the real pipeline, not a simplified stand-in.
"""

import re
import tempfile

from src.embeddings.embedder import load_embedding_model
from src.evaluation.retrieval_metrics import evaluate_retrieval
from src.reranking.flashrank_reranker import load_reranker
from src.reranking.pipeline import retrieve_and_rerank
from src.retrieval.bm25_retriever import bm25_search, build_bm25_index
from src.retrieval.hybrid_retriever import hybrid_search
from src.retrieval.vector_store import get_chroma_client, get_or_create_collection, index_chunks, semantic_search

ALL_METHODS = ("semantic", "bm25", "hybrid", "hybrid_rerank")

METHOD_DISPLAY_NAMES = {
    "semantic": "Semantic Retrieval",
    "bm25": "BM25",
    "hybrid": "Hybrid Retrieval",
    "hybrid_rerank": "Hybrid + FlashRank",
}


def build_finqa_chunks(example: dict) -> list[dict]:
    """
    Turn one FinQA example's report into chunk dicts, one per sentence
    / table row -- the same shape the rest of the project's retrieval
    functions expect (chunk_id, document_name, page_number, text,
    company, year).

    Args:
        example: One example from finqa_loader.load_finqa_examples().

    Returns:
        A list of chunk dicts, in document order.
    """
    chunks = []
    for i, sentence in enumerate(example["document_sentences"]):
        chunks.append({
            "chunk_id": f"{example['id']}__s{i}",
            "document_name": example["id"],
            "page_number": 0,
            "text": sentence,
            "company": "FINQA",
            "year": 0,
        })
    return chunks


def match_gold_facts_to_chunks(chunks: list[dict], gold_facts: list[str]) -> set[str]:
    """
    Map FinQA's gold-evidence text spans onto the chunk_ids built by
    build_finqa_chunks().

    Uses substring matching (not exact equality) in each direction,
    because FinQA's table-row gold_inds are rendered with their own
    formatting that won't exactly match _table_row_to_text()'s " | "
    join -- but one will normally still contain a recognizable
    fragment of the other for a genuine match.

    Args:
        chunks: Chunks from build_finqa_chunks() for the same example.
        gold_facts: The example's "gold_facts" list.

    Returns:
        The set of chunk_ids judged relevant. Can be empty if none of
        the gold facts could be matched to a chunk (e.g. an unusual
        table formatting) -- callers should skip such examples rather
        than evaluate against an empty/incorrect relevance set.
    """
    relevant_ids = set()
    for fact in gold_facts:
        fact_clean = re.sub(r"\s+", " ", fact.strip().lower())
        if not fact_clean:
            continue
        for chunk in chunks:
            chunk_clean = re.sub(r"\s+", " ", chunk["text"].strip().lower())
            if not chunk_clean:
                continue
            if fact_clean in chunk_clean or chunk_clean in fact_clean:
                relevant_ids.add(chunk["chunk_id"])
    return relevant_ids


def _sanitize_collection_name(raw_name: str) -> str:
    """ChromaDB collection names only allow letters, digits, - and _."""
    safe = re.sub(r"[^a-zA-Z0-9_-]", "_", raw_name)
    safe = safe.strip("_-")[:60]
    return safe or "finqa_example"


def _retrieved_ids(method: str, query: str, collection, bm25_index, embedding_model, reranker, k: int) -> list[str]:
    """Run one retrieval method and return just its ranked chunk_ids."""
    if method == "semantic":
        results = semantic_search(collection, query, embedding_model=embedding_model, top_k=k)
    elif method == "bm25":
        results = bm25_search(bm25_index, query, top_k=k)
    elif method == "hybrid":
        results = hybrid_search(
            query, collection, bm25_index,
            embedding_model=embedding_model, top_k=k, candidate_pool_size=max(k, 20),
        )
    elif method == "hybrid_rerank":
        results = retrieve_and_rerank(
            query, collection, bm25_index,
            embedding_model=embedding_model, reranker=reranker,
            candidate_pool_size=30, final_top_k=k,
        )
    else:
        raise ValueError(f"Unknown retrieval method: '{method}'. Expected one of {ALL_METHODS}.")

    return [r["chunk_id"] for r in results]


def evaluate_retrieval_methods(
    examples: list[dict],
    methods: tuple = ALL_METHODS,
    k: int = 5,
    embedding_model=None,
    reranker=None,
) -> dict:
    """
    Evaluate and compare retrieval methods across a set of FinQA examples.

    For each example: build its own small index, map its gold evidence
    to chunk_ids, then run every method and record whether it found
    that evidence. Examples whose gold evidence can't be matched to
    any chunk are skipped (see match_gold_facts_to_chunks) rather than
    scored against an empty/wrong relevance set.

    Args:
        examples: Output of finqa_loader.load_finqa_examples().
        methods: Which retrieval methods to compare.
        k: The K used for Recall@K and Precision@K.
        embedding_model: A pre-loaded SentenceTransformer, reused
            across every example. If None, loads the default once.
        reranker: A pre-loaded FlashRank Ranker, reused across every
            example. If None, loads the default once.

    Returns:
        {
            "semantic": {"recall@5": ..., "precision@5": ..., "mrr": ..., "num_queries": ...},
            "bm25": {...},
            "hybrid": {...},
            "hybrid_rerank": {...},
            "num_examples_used": 27,
            "num_examples_skipped": 3,
        }
    """
    if embedding_model is None:
        embedding_model = load_embedding_model()
    if reranker is None:
        reranker = load_reranker()

    per_method_query_results = {method: [] for method in methods}
    skipped = 0

    for example in examples:
        chunks = build_finqa_chunks(example)
        relevant_ids = match_gold_facts_to_chunks(chunks, example["gold_facts"])

        if not relevant_ids:
            skipped += 1
            continue

        with tempfile.TemporaryDirectory() as tmp_dir:
            client = get_chroma_client(tmp_dir)
            collection = get_or_create_collection(client, collection_name=_sanitize_collection_name(example["id"]))
            index_chunks(collection, chunks, embedding_model=embedding_model)
            bm25_index = build_bm25_index(chunks)

            for method in methods:
                retrieved_ids = _retrieved_ids(
                    method, example["question"], collection, bm25_index, embedding_model, reranker, k,
                )
                per_method_query_results[method].append({
                    "retrieved_ids": retrieved_ids,
                    "relevant_ids": relevant_ids,
                })

    summary = {
        method: evaluate_retrieval(results, k=k)
        for method, results in per_method_query_results.items()
    }
    summary["num_examples_used"] = len(examples) - skipped
    summary["num_examples_skipped"] = skipped
    return summary


def format_comparison_table(summary: dict, k: int = 5) -> str:
    """
    Render an evaluate_retrieval_methods() summary as the plain-text
    table shown in sections 25/27 of the spec.

    Args:
        summary: Output of evaluate_retrieval_methods().
        k: The K used when the summary was computed (for the column headers).

    Returns:
        A formatted string table, e.g.:
            Method                  Recall@5     Precision@5   MRR
            ------------------------------------------------------------
            Semantic Retrieval      0.620        0.180         0.550
            BM25                    0.710        0.200         0.680
            Hybrid Retrieval        0.750        0.210         0.720
            Hybrid + FlashRank      0.800         0.240         0.770
    """
    methods = [m for m in ALL_METHODS if m in summary]
    header = f"{'Method':<24}{'Recall@' + str(k):<13}{'Precision@' + str(k):<14}{'MRR':<8}"
    lines = [header, "-" * len(header)]

    for method in methods:
        metrics = summary[method]
        name = METHOD_DISPLAY_NAMES.get(method, method)
        lines.append(
            f"{name:<24}{metrics[f'recall@{k}']:<13.3f}{metrics[f'precision@{k}']:<14.3f}{metrics['mrr']:<8.3f}"
        )

    lines.append("")
    lines.append(
        f"({summary.get('num_examples_used', 0)} examples used, "
        f"{summary.get('num_examples_skipped', 0)} skipped -- gold evidence could not be matched to a chunk)"
    )
    return "\n".join(lines)
