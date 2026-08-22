"""
retrieval_metrics.py

Recall@K, Precision@K, and MRR, per section 25 of the project spec.

These are plain, dataset-agnostic functions: given what a retriever
returned (an ordered list of chunk_ids) and what should have been
returned (a set of relevant chunk_ids), they measure how well the
retriever did. They don't know or care whether the ids came from
FinQA (retrieval_eval.py) or anywhere else -- keeping them generic
makes them independently testable without needing FinQA, an embedding
model, or a network connection at all.

    Recall@K    -> of all the relevant chunks, what fraction did we
                   find somewhere in the top K results?
    Precision@K -> of the K chunks we returned, what fraction were
                   actually relevant?
    MRR         -> on average, how close to the top was the FIRST
                   relevant chunk? (1.0 = always rank 1, 0 = never found)
"""


def recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int = 5) -> float:
    """
    Fraction of relevant chunks that appear somewhere in the top k
    retrieved results.

    Args:
        retrieved_ids: Chunk ids in ranked order (best first).
        relevant_ids: The set of chunk ids that are actually relevant.
        k: How many of the top retrieved_ids to consider.

    Returns:
        A value in [0, 1]. Returns 0.0 if relevant_ids is empty
        (nothing to recall).
    """
    if not relevant_ids:
        return 0.0
    top_k = set(retrieved_ids[:k])
    found = top_k & relevant_ids
    return len(found) / len(relevant_ids)


def precision_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int = 5) -> float:
    """
    Fraction of the top k retrieved results that are actually relevant.

    Args:
        retrieved_ids: Chunk ids in ranked order (best first).
        relevant_ids: The set of chunk ids that are actually relevant.
        k: How many of the top retrieved_ids to consider.

    Returns:
        A value in [0, 1]. Returns 0.0 if no results were retrieved.
    """
    top_k = retrieved_ids[:k]
    if not top_k:
        return 0.0
    found = set(top_k) & relevant_ids
    return len(found) / len(top_k)


def reciprocal_rank(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
    """
    1 / (rank of the first relevant result), or 0.0 if none of the
    retrieved results are relevant.

    Args:
        retrieved_ids: Chunk ids in ranked order (best first).
        relevant_ids: The set of chunk ids that are actually relevant.

    Returns:
        A value in [0, 1]. 1.0 means the first result was relevant;
        0.5 means the first relevant result was rank 2; and so on.
    """
    for rank, chunk_id in enumerate(retrieved_ids, start=1):
        if chunk_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def evaluate_retrieval(per_query_results: list[dict], k: int = 5) -> dict:
    """
    Average Recall@K, Precision@K, and MRR across a set of queries.

    Args:
        per_query_results: One dict per query:
            {"retrieved_ids": [...], "relevant_ids": {...}}
        k: The K to use for Recall@K and Precision@K.

    Returns:
        {
            f"recall@{k}": 0.75,
            f"precision@{k}": 0.21,
            "mrr": 0.72,
            "num_queries": 30,
        }
        All metrics are 0.0 if per_query_results is empty.
    """
    if not per_query_results:
        return {f"recall@{k}": 0.0, f"precision@{k}": 0.0, "mrr": 0.0, "num_queries": 0}

    recalls = [recall_at_k(r["retrieved_ids"], r["relevant_ids"], k) for r in per_query_results]
    precisions = [precision_at_k(r["retrieved_ids"], r["relevant_ids"], k) for r in per_query_results]
    reciprocal_ranks = [reciprocal_rank(r["retrieved_ids"], r["relevant_ids"]) for r in per_query_results]

    n = len(per_query_results)
    return {
        f"recall@{k}": sum(recalls) / n,
        f"precision@{k}": sum(precisions) / n,
        "mrr": sum(reciprocal_ranks) / n,
        "num_queries": n,
    }
