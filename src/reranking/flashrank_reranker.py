"""
flashrank_reranker.py

Wraps FlashRank: a lightweight cross-encoder reranker.

Why we need this on top of hybrid_retriever.py:

    Hybrid retrieval (semantic + BM25) is fast because it scores the
    query against each chunk independently ("bi-encoder" style) — it
    never lets the query and a chunk's text actually attend to each
    other. That's what makes it fast enough to search over thousands
    of chunks, but it also makes the ranking a bit noisy: a chunk can
    score well on raw similarity/keyword overlap without actually
    answering the question.

    FlashRank fixes the ranking, not the search. It's a cross-encoder:
    it reads the query and a chunk's text together and produces a
    single relevance score. That's far more accurate, but too slow to
    run over an entire collection — so per section 15 of the project
    spec, we only rerank the top 20-30 candidates that hybrid
    retrieval already narrowed things down to, and keep just the best
    5-8 of those to send to the LLM.

        Hybrid Retrieval -> top 20-30 chunks -> FlashRank -> top 5-8

This module only wraps FlashRank itself (load the model, rerank a
list of chunks). Combining it with hybrid_retriever.py into one
end-to-end call lives in pipeline.py, following the same split used
in Phase 3 (vector_store.py / bm25_retriever.py stay independent;
hybrid_retriever.py is what wires them together).
"""

from pathlib import Path

from flashrank import Ranker, RerankRequest

# "ms-marco-MiniLM-L-12-v2" is FlashRank's recommended general-purpose
# default: small enough to run on CPU with no GPU required, and
# accurate enough for reranking a few dozen candidates. Not claimed to
# be optimal for financial text specifically — a starting point, same
# as the hybrid retrieval weights in Phase 3.
DEFAULT_MODEL_NAME = "ms-marco-MiniLM-L-12-v2"

# FlashRank downloads its model files here the first time it runs,
# then reuses them on every later run. Kept inside the project (not
# a system-wide path like "/opt") so it works without extra
# permissions and is easy to find/clear. Git-ignored — see .gitignore.
DEFAULT_CACHE_DIR = "flashrank_cache"


def load_reranker(
    model_name: str = DEFAULT_MODEL_NAME,
    cache_dir: str = DEFAULT_CACHE_DIR,
) -> Ranker:
    """
    Load a FlashRank cross-encoder reranker.

    The first call for a given model_name downloads its weights into
    cache_dir (requires internet access once); later calls reuse the
    cached files and work fully offline.

    Args:
        model_name: FlashRank model to load. See
            https://github.com/PrithivirajDamodaran/FlashRank for the
            list of available models and their size/accuracy tradeoffs.
        cache_dir: Folder to download/cache model weights into.
            Created automatically if it doesn't exist.

    Returns:
        A FlashRank Ranker, ready for rerank_chunks().
    """
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    return Ranker(model_name=model_name, cache_dir=cache_dir)


def rerank_chunks(
    query: str,
    chunks: list[dict],
    ranker: Ranker | None = None,
    top_k: int = 8,
) -> list[dict]:
    """
    Rerank a list of retrieved chunks against the query using FlashRank,
    and return the best top_k.

    Args:
        query: The user's natural-language question.
        chunks: Candidate chunks to rerank — typically the output of
            hybrid_retriever.hybrid_search(). Each dict must have at
            least "chunk_id" and "text"; any other fields (document_name,
            page_number, company, year, score, semantic_score,
            bm25_score, ...) are carried through unchanged.
        ranker: A pre-loaded Ranker from load_reranker(). If None,
            loads the default model — pass one in explicitly when
            reranking many queries in a row, so the model is only
            loaded once.
        top_k: Number of reranked results to return (per section 15,
            the pipeline narrows ~20-30 candidates down to 5-8).

    Returns:
        A list of up to top_k chunk dicts, ranked best-first, each
        with two additional fields:
            {
                ...all original chunk fields...,
                "hybrid_score": 0.81,   # the incoming "score", kept for
                                        # debugging/logging (section 15)
                "score": 0.97,          # FlashRank's cross-encoder
                                        # relevance score, replaces the
                                        # incoming hybrid score
                "rerank_score": 0.97,   # same value as "score", named
                                        # explicitly so it survives even
                                        # if this dict is merged with
                                        # one that also has a "score" key
            }

    Raises:
        ValueError: If query is empty, or any chunk is missing
            "chunk_id" or "text".
    """
    if not query or not query.strip():
        raise ValueError("rerank_chunks() received an empty query.")
    if not chunks:
        return []

    for chunk in chunks:
        missing = {"chunk_id", "text"} - chunk.keys()
        if missing:
            raise ValueError(f"Chunk is missing required field(s): {missing}. Chunk: {chunk}")

    if ranker is None:
        ranker = load_reranker()

    passages = [{"id": chunk["chunk_id"], "text": chunk["text"]} for chunk in chunks]
    rerank_request = RerankRequest(query=query, passages=passages)
    reranked = ranker.rerank(rerank_request)

    chunks_by_id = {chunk["chunk_id"]: chunk for chunk in chunks}

    output = []
    for item in reranked[:top_k]:
        original = chunks_by_id[item["id"]]
        entry = dict(original)
        entry["hybrid_score"] = original.get("score")
        entry["rerank_score"] = float(item["score"])
        entry["score"] = float(item["score"])
        output.append(entry)

    return output
