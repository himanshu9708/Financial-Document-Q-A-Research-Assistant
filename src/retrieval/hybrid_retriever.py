"""
hybrid_retriever.py

Combines semantic search (vector_store.semantic_search) and keyword
search (bm25_retriever.bm25_search) into a single ranked list.

The two retrievers produce scores on completely different scales:
    - Semantic similarity is roughly in [0, 1] (cosine similarity).
    - BM25 scores are unbounded (a very keyword-heavy match might
      score 8.0, a weak one 0.3).

So we can't just add the raw scores — a BM25 score of 4.0 would
always dominate a semantic score of 0.9 even if the semantic match
is actually more relevant. We fix this with min-max normalization
(normalize_scores) before combining, per section 14 of the project
spec.

    semantic_weight = 0.7
    keyword_weight  = 0.3

These defaults are a starting point, not claimed-optimal — they're
exactly what Phase 7's retrieval evaluation (Recall@K, Precision@K,
MRR) exists to validate or correct.
"""

DEFAULT_SEMANTIC_WEIGHT = 0.7
DEFAULT_KEYWORD_WEIGHT = 0.3


def normalize_scores(results: list[dict]) -> list[dict]:
    """
    Min-max normalize the "score" field of a list of results to [0, 1],
    so results from different retrievers become comparable.

    Args:
        results: List of result dicts, each with a "score" key (as
            returned by semantic_search() or bm25_search()).

    Returns:
        A new list of dicts (originals untouched) with "score"
        replaced by its normalized value. If all input scores are
        equal (including the single-result case), every normalized
        score is set to 1.0 rather than dividing by zero.
    """
    if not results:
        return []

    scores = [r["score"] for r in results]
    min_score, max_score = min(scores), max(scores)

    normalized = []
    for r in results:
        r_copy = dict(r)
        if max_score == min_score:
            r_copy["score"] = 1.0
        else:
            r_copy["score"] = (r["score"] - min_score) / (max_score - min_score)
        normalized.append(r_copy)
    return normalized


def hybrid_search(
    query: str,
    collection,
    bm25_index,
    embedding_model=None,
    top_k: int = 20,
    candidate_pool_size: int = 30,
    semantic_weight: float = DEFAULT_SEMANTIC_WEIGHT,
    keyword_weight: float = DEFAULT_KEYWORD_WEIGHT,
    companies: list[str] | None = None,
) -> list[dict]:
    """
    Retrieve chunks using both semantic and BM25 search, then combine
    and re-rank them by a weighted sum of their normalized scores.

    Args:
        query: The user's natural-language question.
        collection: A ChromaDB collection (see vector_store.py).
        bm25_index: A BM25Index (see bm25_retriever.py).
        embedding_model: A pre-loaded SentenceTransformer, passed
            through to semantic_search(). If None, loads the default.
        top_k: Number of final, combined results to return. This
            pipeline's `candidate_pool_size` results feed into
            Phase 4's FlashRank reranker, which then narrows further.
        candidate_pool_size: How many results to pull from *each*
            retriever before combining, per section 15 of the spec
            (top 20-30 chunks -> FlashRank -> top 5-8).
        semantic_weight: Weight given to the (normalized) semantic score.
        keyword_weight: Weight given to the (normalized) BM25 score.
        companies: If given, only search chunks from these companies —
            passed through to both semantic_search() and bm25_search().
            None searches every indexed company.

    Returns:
        A list of up to top_k dicts, ranked best-first by combined score:
            {
                "chunk_id": "...",
                "text": "...",
                "document_name": "...",
                "page_number": 10,
                "company": "AAPL",
                "year": 2024,
                "score": 0.81,           # combined, normalized score
                "semantic_score": 0.9,   # normalized component, for debugging
                "bm25_score": 0.4,       # normalized component, for debugging
            }

    Raises:
        ValueError: If semantic_weight + keyword_weight is not > 0, or
            if query is empty.
    """
    if not query or not query.strip():
        raise ValueError("hybrid_search() received an empty query.")
    if semantic_weight + keyword_weight <= 0:
        raise ValueError("semantic_weight + keyword_weight must be greater than 0.")

    # Imported here (not at module top) to keep this module testable
    # without requiring both heavy dependencies to be importable at
    # collection-build time.
    from src.retrieval.vector_store import semantic_search
    from src.retrieval.bm25_retriever import bm25_search

    semantic_results = normalize_scores(
        semantic_search(
            collection, query, embedding_model=embedding_model,
            top_k=candidate_pool_size, companies=companies,
        )
    )
    bm25_results = normalize_scores(
        bm25_search(bm25_index, query, top_k=candidate_pool_size, companies=companies)
    )

    combined = _combine_results(semantic_results, bm25_results, semantic_weight, keyword_weight)
    combined.sort(key=lambda r: r["score"], reverse=True)
    return combined[:top_k]


def _combine_results(
    semantic_results: list[dict],
    bm25_results: list[dict],
    semantic_weight: float,
    keyword_weight: float,
) -> list[dict]:
    """
    Merge two result lists by chunk_id, computing each chunk's
    weighted combined score. A chunk found by only one retriever still
    gets included — its missing side's normalized score is treated as 0,
    not skipped, so a strong single-retriever match can still surface.
    """
    by_id: dict[str, dict] = {}

    for r in semantic_results:
        entry = dict(r)
        entry["semantic_score"] = r["score"]
        entry["bm25_score"] = 0.0
        by_id[r["chunk_id"]] = entry

    for r in bm25_results:
        if r["chunk_id"] in by_id:
            by_id[r["chunk_id"]]["bm25_score"] = r["score"]
        else:
            entry = dict(r)
            entry["semantic_score"] = 0.0
            entry["bm25_score"] = r["score"]
            by_id[r["chunk_id"]] = entry

    combined = []
    for entry in by_id.values():
        entry["score"] = (
            semantic_weight * entry["semantic_score"]
            + keyword_weight * entry["bm25_score"]
        )
        combined.append(entry)

    return combined
