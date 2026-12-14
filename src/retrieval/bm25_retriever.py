"""
bm25_retriever.py

Keyword retrieval using BM25 (via rank_bm25). This complements
semantic search (embedder.py + vector_store.py):

    Semantic Search
    -> understands meaning, e.g. matches "sales increase" to a chunk
       about "revenue growth" even with no shared words.

    BM25
    -> finds exact words, phrases, numbers, company names, and
       financial terminology. If a question asks for "$391.0 billion"
       or "Form 10-K Item 7A", BM25 is what reliably finds the chunk
       that contains that exact string — embeddings can blur past
       exact numbers since they encode overall meaning, not precise
       tokens.

Financial documents benefit from both, which is why Phase 3's
hybrid_retriever.py combines them instead of picking one.
"""

import pickle
import re
from dataclasses import dataclass
from pathlib import Path

from rank_bm25 import BM25Okapi


@dataclass
class BM25Index:
    """
    Bundles everything needed to search and to save/reload the index:
    the fitted BM25Okapi model plus the original chunk dicts (BM25Okapi
    itself only stores tokenized text, not our metadata).
    """
    bm25: BM25Okapi
    chunks: list[dict]


def _tokenize(text: str) -> list[str]:
    """
    Lowercase, word-level tokenizer. Deliberately simple: BM25 counts
    exact token overlaps, so keeping tokenization predictable (no
    stemming/lemmatizing) makes it easier to reason about why a chunk
    did or didn't match.
    """
    return re.findall(r"[a-z0-9]+", text.lower())


def build_bm25_index(chunks: list[dict]) -> BM25Index:
    """
    Build a BM25 index over a list of chunks.

    Args:
        chunks: List of chunk dicts from src/chunking/chunker.py (must
            each have a "text" field, plus chunk_id/document_name/
            page_number/company/year for results to carry metadata).

    Returns:
        A BM25Index ready for bm25_search().

    Raises:
        ValueError: If chunks is empty.
    """
    if not chunks:
        raise ValueError("build_bm25_index() received an empty list of chunks.")

    tokenized_corpus = [_tokenize(chunk["text"]) for chunk in chunks]
    bm25 = BM25Okapi(tokenized_corpus)
    return BM25Index(bm25=bm25, chunks=chunks)


def bm25_search(
    index: BM25Index,
    query: str,
    top_k: int = 10,
    companies: list[str] | None = None,
) -> list[dict]:
    """
    Rank chunks by BM25 keyword-match score against the query.

    Args:
        index: A BM25Index from build_bm25_index() (or load_bm25_index()).
        query: The user's natural-language question.
        top_k: Number of results to return.
        companies: If given, only consider chunks whose "company"
            metadata is in this list. None searches every chunk in
            the index. See vector_store.semantic_search() for the
            matching parameter on the semantic side.

    Returns:
        A list of up to top_k dicts, ranked best-first:
            {
                "chunk_id": "...",
                "text": "...",
                "document_name": "...",
                "page_number": 10,
                "company": "AAPL",
                "year": 2024,
                "score": 4.7,   # raw BM25 score; unbounded, not a probability
            }
        Chunks with a score of 0 (no keyword overlap at all) are
        excluded — a zero-overlap "match" isn't a real match.
    """
    tokenized_query = _tokenize(query)
    scores = index.bm25.get_scores(tokenized_query)

    scored_chunks = [
    (score, chunk)
    for score, chunk in zip(scores, index.chunks)
    if companies is None or chunk["company"] in companies
]
    scored_chunks.sort(key=lambda pair: pair[0], reverse=True)

    output = []
    for score, chunk in scored_chunks[:top_k]:
        output.append({
            "chunk_id": chunk["chunk_id"],
            "text": chunk["text"],
            "document_name": chunk["document_name"],
            "page_number": chunk["page_number"],
            "company": chunk["company"],
            "year": chunk["year"],
            "score": float(score),
        })
    return output


def save_bm25_index(index: BM25Index, path: str) -> None:
    """
    Persist a BM25Index to disk (pickle) so it doesn't need to be
    rebuilt from scratch on every app restart.

    Args:
        index: A BM25Index from build_bm25_index().
        path: File path to write to, e.g. "data/processed/bm25_index.pkl".
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(index, f)


def load_bm25_index(path: str) -> BM25Index:
    """
    Load a previously saved BM25Index.

    Args:
        path: File path written by save_bm25_index().

    Returns:
        The loaded BM25Index.

    Raises:
        FileNotFoundError: If path does not exist.
    """
    if not Path(path).exists():
        raise FileNotFoundError(
            f"No BM25 index found at {path}. Run the indexing pipeline "
            f"(src/ingestion/build_vector_index.py) first."
        )
    with open(path, "rb") as f:
        return pickle.load(f)
