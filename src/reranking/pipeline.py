"""
pipeline.py

Wires Phase 3's hybrid retrieval together with Phase 4's FlashRank
reranker into the single call the rest of the app will use:

    Question -> Hybrid Retrieval (top 20-30) -> FlashRank -> top 5-8

This mirrors how hybrid_retriever.py sits on top of vector_store.py +
bm25_retriever.py: the individual pieces (hybrid_search, rerank_chunks)
stay independently testable, and this module just calls them in order.

Section 15 of the project spec asks us to display or log the retrieved
chunks, their retrieval score, the reranking result, and the final
selected evidence — log_retrieval_debug() below does that in plain
text so it's easy to read in a terminal or notebook while developing.
LangChain's RAG chain (Phase 5) will call retrieve_and_rerank() the
same way.
"""

from src.reranking.flashrank_reranker import DEFAULT_MODEL_NAME, load_reranker, rerank_chunks
from src.retrieval.hybrid_retriever import DEFAULT_KEYWORD_WEIGHT, DEFAULT_SEMANTIC_WEIGHT, hybrid_search

DEFAULT_CANDIDATE_POOL_SIZE = 30
DEFAULT_FINAL_TOP_K = 6


def retrieve_and_rerank(
    query: str,
    collection,
    bm25_index,
    embedding_model=None,
    reranker=None,
    candidate_pool_size: int = DEFAULT_CANDIDATE_POOL_SIZE,
    final_top_k: int = DEFAULT_FINAL_TOP_K,
    semantic_weight: float = DEFAULT_SEMANTIC_WEIGHT,
    keyword_weight: float = DEFAULT_KEYWORD_WEIGHT,
    companies: list[str] | None = None,
) -> list[dict]:
    """
    Run the full Phase 3 + Phase 4 retrieval pipeline for one query:
    hybrid retrieval, then FlashRank reranking.

    Args:
        query: The user's natural-language question.
        collection: A ChromaDB collection (see retrieval/vector_store.py).
        bm25_index: A BM25Index (see retrieval/bm25_retriever.py).
        embedding_model: A pre-loaded SentenceTransformer, passed
            through to hybrid_search(). If None, loads the default.
        reranker: A pre-loaded FlashRank Ranker, passed through to
            rerank_chunks(). If None, loads the default model — pass
            one in explicitly (from load_reranker()) when answering
            many queries in a row, so the model loads only once.
        candidate_pool_size: How many chunks hybrid retrieval pulls
            from *each* of semantic/BM25 search before combining, and
            therefore roughly how many candidates FlashRank reranks.
        final_top_k: How many reranked chunks to keep as the evidence
            passed on to the LLM.
        semantic_weight: Passed through to hybrid_search().
        keyword_weight: Passed through to hybrid_search().
        companies: If given, only retrieve chunks from these companies
            — passed through to hybrid_search(). None searches every
            indexed company. This is what the Streamlit app's
            "Available Documents" checkboxes (Phase 8) control.

    Returns:
        A list of up to final_top_k chunk dicts, ranked best-first by
        FlashRank's cross-encoder score — see rerank_chunks() for the
        exact fields on each dict.
    """
    hybrid_results = hybrid_search(
        query,
        collection,
        bm25_index,
        embedding_model=embedding_model,
        top_k=candidate_pool_size,
        candidate_pool_size=candidate_pool_size,
        semantic_weight=semantic_weight,
        keyword_weight=keyword_weight,
        companies=companies,
    )

    if reranker is None:
        reranker = load_reranker(DEFAULT_MODEL_NAME)

    return rerank_chunks(query, hybrid_results, ranker=reranker, top_k=final_top_k)


def log_retrieval_debug(query: str, hybrid_results: list[dict], reranked_results: list[dict]) -> None:
    """
    Print a plain-text trace of one retrieval pipeline run, per
    section 15 of the project spec: what was retrieved, its retrieval
    score, the reranking result, and which evidence was finally
    selected. Meant for development/debugging (terminal, notebook),
    not for the end-user-facing answer.

    Args:
        query: The question that was searched for.
        hybrid_results: Output of hybrid_search() (or
            hybrid_retriever's candidate pool) — the pre-rerank list.
        reranked_results: Output of rerank_chunks() — the final,
            selected evidence.
    """
    reranked_ids = {r["chunk_id"] for r in reranked_results}

    print(f'Query: "{query}"')
    print(f"\nHybrid retrieval candidates ({len(hybrid_results)}):")
    for rank, r in enumerate(hybrid_results, start=1):
        kept = "-> selected by reranker" if r["chunk_id"] in reranked_ids else ""
        print(
            f"  {rank:>2}. {r['chunk_id']:<40} hybrid_score={r['score']:.3f} "
            f"(semantic={r['semantic_score']:.3f}, bm25={r['bm25_score']:.3f}) {kept}"
        )

    print(f"\nFlashRank reranked evidence ({len(reranked_results)} selected):")
    for rank, r in enumerate(reranked_results, start=1):
        print(
            f"  {rank}. {r['chunk_id']:<40} rerank_score={r['rerank_score']:.3f} "
            f"| {r['document_name']} p.{r['page_number']}"
        )
