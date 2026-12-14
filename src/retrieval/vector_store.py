"""
vector_store.py

Wraps ChromaDB: a local, persistent vector database that stores each
chunk's text, embedding, and metadata together, and lets us ask "which
chunks are semantically closest to this query?"

We use a PersistentClient (writes to disk under DEFAULT_PERSIST_DIR) so
the index survives between runs — the application should never need to
re-embed every chunk just because the Streamlit app restarted. See
index_chunks() for how we avoid re-indexing chunks that are already there.
"""

from pathlib import Path

import chromadb
from chromadb.api.models.Collection import Collection

from src.embeddings.embedder import create_embeddings, load_embedding_model

DEFAULT_PERSIST_DIR = "chroma_db"
DEFAULT_COLLECTION_NAME = "financial_documents"


def get_chroma_client(persist_directory: str = DEFAULT_PERSIST_DIR) -> chromadb.ClientAPI:
    """
    Create (or connect to) a local, on-disk ChromaDB client.

    Args:
        persist_directory: Folder ChromaDB writes its index files to.
            Created automatically if it doesn't exist.

    Returns:
        A ChromaDB PersistentClient.
    """
    Path(persist_directory).mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=persist_directory)


def get_or_create_collection(
    client: chromadb.ClientAPI,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> Collection:
    """
    Get the named collection, creating it if it doesn't exist yet.

    Args:
        client: A ChromaDB client from get_chroma_client().
        collection_name: Name for this set of chunks. Using a fixed
            name means re-running the app reconnects to the same
            index instead of creating a new one each time.

    Returns:
        A ChromaDB Collection, using cosine similarity as the distance
        metric (the standard choice for sentence-transformers embeddings).
    """
    return client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def index_chunks(
    collection: Collection,
    chunks: list[dict],
    embedding_model=None,
    force_reindex: bool = False,
) -> int:
    """
    Embed a list of chunks and add them to the ChromaDB collection.

    Skips chunks whose chunk_id is already present in the collection,
    unless force_reindex=True — this is what makes indexing safe to
    re-run without duplicating or re-embedding everything from scratch
    every time the app starts.

    Args:
        collection: A ChromaDB collection from get_or_create_collection().
        chunks: List of chunk dicts from src/chunking/chunker.py, each
            with chunk_id, document_name, page_number, text, company, year.
        embedding_model: A pre-loaded SentenceTransformer. If None,
            loads the default model.
        force_reindex: If True, re-embeds and overwrites chunks even if
            their chunk_id already exists in the collection.

    Returns:
        The number of chunks actually embedded and added/updated.

    Raises:
        ValueError: If chunks is empty, or if any chunk is missing a
            required field.
    """
    if not chunks:
        raise ValueError("index_chunks() received an empty list of chunks.")

    required_fields = {"chunk_id", "document_name", "page_number", "text", "company", "year"}
    for chunk in chunks:
        missing = required_fields - chunk.keys()
        if missing:
            raise ValueError(f"Chunk is missing required field(s): {missing}. Chunk: {chunk}")

    if not force_reindex:
        existing_ids = set(collection.get(ids=[c["chunk_id"] for c in chunks])["ids"])
        chunks = [c for c in chunks if c["chunk_id"] not in existing_ids]

    if not chunks:
        return 0

    if embedding_model is None:
        embedding_model = load_embedding_model()

    texts = [c["text"] for c in chunks]
    embeddings = create_embeddings(texts, model=embedding_model)

    ids = [c["chunk_id"] for c in chunks]
    metadatas = [
        {
            "document_name": c["document_name"],
            "page_number": c["page_number"],
            "company": c["company"],
            "year": c["year"],
        }
        for c in chunks
    ]

    collection.upsert(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)
    return len(chunks)


def semantic_search(
    collection: Collection,
    query: str,
    embedding_model=None,
    top_k: int = 10,
    companies: list[str] | None = None,
) -> list[dict]:
    """
    Find the chunks whose embeddings are most semantically similar to
    the query.

    Args:
        collection: A ChromaDB collection populated by index_chunks().
        query: The user's natural-language question.
        embedding_model: A pre-loaded SentenceTransformer. If None,
            loads the default model.
        top_k: Number of results to return.
        companies: If given, only search chunks whose "company" metadata
            is in this list (e.g. ["AAPL", "MSFT"]). None searches
            every indexed company — this is what powers the "Available
            Documents" checkboxes in the Streamlit app (Phase 8).

    Returns:
        A list of up to top_k dicts, ranked best-first:
            {
                "chunk_id": "...",
                "text": "...",
                "document_name": "...",
                "page_number": 10,
                "company": "AAPL",
                "year": 2024,
                "score": 0.83,   # similarity in [0, 1]-ish range; higher = more similar
            }
    """
    if embedding_model is None:
        embedding_model = load_embedding_model()

    query_embedding = create_embeddings([query], model=embedding_model)[0]

    where_filter = {"company": {"$in": companies}} if companies else None

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        where=where_filter,
    )

    output = []
    ids = results["ids"][0]
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    for chunk_id, text, metadata, distance in zip(ids, documents, metadatas, distances):
        # Cosine distance -> similarity. ChromaDB's cosine distance is
        # (1 - cosine_similarity), so similarity = 1 - distance.
        similarity = 1 - distance
        output.append({
            "chunk_id": chunk_id,
            "text": text,
            "document_name": metadata["document_name"],
            "page_number": metadata["page_number"],
            "company": metadata["company"],
            "year": metadata["year"],
            "score": similarity,
        })

    return output


def list_indexed_companies(collection: Collection) -> list[str]:
    """
    List the distinct "company" values currently indexed in the
    collection, sorted alphabetically.

    Used by the Streamlit app (Phase 8) to build its "Available
    Documents" checkbox list from whatever has actually been indexed,
    instead of a hard-coded company list.

    Args:
        collection: A ChromaDB collection populated by index_chunks().

    Returns:
        A sorted list of unique company names. Empty if the collection
        has no chunks yet.
    """
    all_metadata = collection.get()["metadatas"]
    if not all_metadata:
        return []
    return sorted({metadata["company"] for metadata in all_metadata})


def delete_document_chunks(
    collection: Collection,
    document_name: str,
) -> int:
    """
    Delete all ChromaDB chunks belonging to a specific document.

    Other documents from the same company remain untouched.

    Returns:
        Number of deleted chunks.
    """

    result = collection.get(
        where={"document_name": document_name},
        include=[],
    )

    chunk_ids = result["ids"]

    if not chunk_ids:
        return 0

    collection.delete(ids=chunk_ids)

    return len(chunk_ids)   