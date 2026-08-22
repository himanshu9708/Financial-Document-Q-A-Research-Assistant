"""
build_vector_index.py

Phase 3 entry point. Reads the chunk JSON files produced by Phase 2
(data/processed/*_chunks.json) and:
    1. Embeds every chunk and stores it in ChromaDB.
    2. Builds a BM25 index over the same chunks and saves it to disk.

This does NOT re-embed chunks that are already in ChromaDB (see
vector_store.index_chunks) unless --force is passed. The BM25 index
is rebuilt in full each run — it's cheap (no embedding calls) and
keeping it in sync with whatever's currently in data/processed/ is
simpler than incrementally patching it.

Usage:
    python -m src.ingestion.build_vector_index
    python -m src.ingestion.build_vector_index --force
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.embeddings.embedder import load_embedding_model
from src.retrieval.vector_store import get_chroma_client, get_or_create_collection, index_chunks
from src.retrieval.bm25_retriever import build_bm25_index, save_bm25_index

DEFAULT_BM25_INDEX_PATH = "data/processed/bm25_index.pkl"


def load_all_chunks(processed_dir: Path) -> list[dict]:
    """
    Load and concatenate every *_chunks.json file in processed_dir.

    Args:
        processed_dir: Directory containing Phase 2's output
            (data/processed).

    Returns:
        A single flat list of all chunks across all documents.
    """
    chunk_files = sorted(processed_dir.glob("*_chunks.json"))
    if not chunk_files:
        print(f"No chunk files found in {processed_dir}. "
              f"Run Phase 2 first: python -m src.ingestion.build_processed_data")
        return []

    all_chunks = []
    for chunk_file in chunk_files:
        with open(chunk_file, "r", encoding="utf-8") as f:
            all_chunks.extend(json.load(f))
    return all_chunks


def main():
    parser = argparse.ArgumentParser(description="Embed chunks into ChromaDB and build a BM25 index.")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--force", action="store_true", help="Re-embed chunks even if already indexed.")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[2]
    processed_dir = project_root / args.processed_dir

    chunks = load_all_chunks(processed_dir)
    if not chunks:
        return

    print(f"Loaded {len(chunks)} chunks from {len(list(processed_dir.glob('*_chunks.json')))} document(s).")

    print("\nLoading embedding model...")
    embedding_model = load_embedding_model()

    print("Connecting to ChromaDB...")
    client = get_chroma_client()
    collection = get_or_create_collection(client)

    print("Embedding + indexing chunks (skips chunks already indexed unless --force)...")
    num_indexed = index_chunks(collection, chunks, embedding_model=embedding_model, force_reindex=args.force)
    print(f"  {num_indexed} chunk(s) newly embedded and stored.")
    print(f"  Collection now has {collection.count()} chunk(s) total.")

    print("\nBuilding BM25 keyword index...")
    bm25_index = build_bm25_index(chunks)
    bm25_path = project_root / DEFAULT_BM25_INDEX_PATH
    save_bm25_index(bm25_index, str(bm25_path))
    print(f"  BM25 index saved to {bm25_path}")

    print("\nPhase 3 indexing complete.")


if __name__ == "__main__":
    main()
