"""
upload_handler.py

Phase 9's "Upload PDF -> Parse -> Clean -> Chunk -> Embed -> Store in
ChromaDB -> Available for Retrieval" pipeline, per section 29 of the
project spec, driven by a user-uploaded file instead of a batch run
over data/raw/.

Reuses the exact same building blocks as Phase 2/3's batch pipeline
(parsing.pdf_parser, parsing.text_cleaner, chunking.chunker,
retrieval.vector_store, retrieval.bm25_retriever) rather than a
separate implementation, so an uploaded document goes through
identical processing to the original 5-company knowledge base.

One deliberate difference from build_processed_data.process_single_pdf():
that function infers company/year from the <ticker>_<year>_10k.pdf
filename convention -- its own docstring already flags that a user's
own PDF won't follow that convention. Here, the caller (the Streamlit
form, or the /upload API request) supplies company/year explicitly
instead of us guessing them from an arbitrary filename.
"""

import json
from hashlib import sha256
from src.ingestion.document_manager import pdf_digest, valid_pdf
import re
from pathlib import Path

from pypdf.errors import PdfReadError

from src.chunking.chunker import create_chunks
from src.ingestion.build_vector_index import DEFAULT_BM25_INDEX_PATH, load_all_chunks
from src.parsing.pdf_parser import parse_pdf
from src.parsing.text_cleaner import clean_text
from src.retrieval.bm25_retriever import build_bm25_index, save_bm25_index
from src.retrieval.vector_store import index_chunks

DEFAULT_RAW_DIR = "data/raw"
DEFAULT_PROCESSED_DIR = "data/processed"


def _sanitize_filename(filename: str) -> str:
    """
    Strip any directory components (never trust a path from an
    upload) and replace anything but letters/digits/dot/dash/
    underscore, so the result is always a single, safe filename.
    """
    name = Path(filename).name  # drop any directory components
    return re.sub(r"[^A-Za-z0-9._-]", "_", name)


def _unique_path(directory: Path, filename: str) -> Path:
    """Avoid overwriting an existing file by appending _1, _2, ... if needed."""
    candidate = directory / filename
    if not candidate.exists():
        return candidate

    stem, suffix = Path(filename).stem, Path(filename).suffix
    counter = 1
    while True:
        candidate = directory / f"{stem}_{counter}{suffix}"
        if not candidate.exists():
            return candidate
        counter += 1


def process_uploaded_pdf(
    pdf_bytes: bytes,
    original_filename: str,
    company: str,
    year: int,
    collection,
    embedding_model=None,
    raw_dir: str = DEFAULT_RAW_DIR,
    processed_dir: str = DEFAULT_PROCESSED_DIR,
    bm25_index_path: str = DEFAULT_BM25_INDEX_PATH,
) -> dict:
    """
    Run one user-uploaded PDF through the full ingestion pipeline and
    make it immediately searchable.

    Args:
        pdf_bytes: The raw PDF file content, e.g. from Streamlit's
            `uploaded_file.getvalue()` or FastAPI's `UploadFile.file.read()`.
        original_filename: The filename the user uploaded, e.g.
            "AAPL-10-K-2025.pdf". Used only for display and as a
            starting point for the saved filename -- never trusted as
            a path (see _sanitize_filename).
        company: Company name/ticker to attach to every chunk, e.g.
            "AAPL". Supplied by the caller -- see module docstring for
            why we don't try to guess this from the filename.
        year: Fiscal year to attach to every chunk, e.g. 2025.
        collection: A ChromaDB collection (see retrieval/vector_store.py).
        embedding_model: A pre-loaded SentenceTransformer, passed to
            index_chunks(). If None, loads the default.
        raw_dir: Directory (relative to the project root) to
            permanently save the uploaded PDF into, alongside the
            original 5-company knowledge base.
        processed_dir: Directory (relative to the project root) to
            save the resulting chunk JSON into, matching Phase 2's
            output convention.
        bm25_index_path: Where (relative to the project root) to save
            the rebuilt BM25 index.

    Returns:
        {
            "filename": "AAPL-10-K-2025.pdf",   # saved filename (may
                                                  # differ from
                                                  # original_filename
                                                  # if it collided)
            "company": "AAPL",
            "year": 2025,
            "num_pages": 84,
            "num_chunks": 210,
        }

    Raises:
        ValueError: If pdf_bytes is empty, company/year are missing,
            or the PDF has no extractable pages.
        PdfReadError: If pdf_bytes is not a valid PDF.
    """
    if not pdf_bytes:
        raise ValueError("The uploaded file is empty.")
    if not company or not company.strip():
        raise ValueError("A company name/ticker is required.")
    if not year:
        raise ValueError("A fiscal year is required.")

    project_root = Path(__file__).resolve().parents[2]
    raw_path_dir = project_root / raw_dir
    processed_path_dir = project_root / processed_dir
    raw_path_dir.mkdir(parents=True, exist_ok=True)
    processed_path_dir.mkdir(parents=True, exist_ok=True)

    safe_filename = _sanitize_filename(original_filename) or "uploaded.pdf"
    # Reuse an existing raw PDF without overwriting it or removing it on parse failure.
    digest = sha256(pdf_bytes).digest()
    matches = [p for p in sorted(raw_path_dir.iterdir(), key=lambda p: p.name != safe_filename)
                     if valid_pdf(p.name) and not p.is_symlink() and p.is_file()
                     and p.stat().st_size == len(pdf_bytes) and pdf_digest(p) == digest]
    existing = matches[0] if matches else None
    pdf_path = existing or _unique_path(raw_path_dir, safe_filename)
    for match in matches:
        if collection.get(where={"document_name": match.name}, include=[])["ids"]:
            raise ValueError(f"This PDF is already indexed as {match.name}.")
    if not existing:
        pdf_path.write_bytes(pdf_bytes)

    try:
        pages = parse_pdf(str(pdf_path))
    except (PdfReadError, ValueError):
        if not existing:
            pdf_path.unlink(missing_ok=True)
        raise

    cleaned_pages = [{**page, "text": clean_text(page["text"])} for page in pages]
    chunks = create_chunks(cleaned_pages, company=company.strip().upper(), year=int(year))

    chunks_path = processed_path_dir / f"{pdf_path.stem}_chunks.json"
    with open(chunks_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)

    if chunks:
        index_chunks(collection, chunks, embedding_model=embedding_model)

    # BM25 has no incremental-update API -- adding one document changes
    # the whole corpus's term statistics, so it's rebuilt from EVERY chunk
    # file in processed_dir (not just this upload). That keeps it
    # authoritative and identical to what a full `build_vector_index.py`
    # run would produce, rather than silently drifting out of sync.
    all_chunks = load_all_chunks(processed_path_dir)
    if all_chunks:
        bm25_index = build_bm25_index(all_chunks)
        save_bm25_index(bm25_index, str(project_root / bm25_index_path))

    return {
        "filename": pdf_path.name,
        "company": company.strip().upper(),
        "year": int(year),
        "num_pages": len(pages),
        "num_chunks": len(chunks),
    }
