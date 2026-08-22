"""
chunker.py

Splits cleaned page text into overlapping chunks and attaches full
source metadata to every chunk, per section 10 of the project spec:

    chunk_id, document_name, page_number, text, company, year

We use LangChain's RecursiveCharacterTextSplitter because it's simple
to reason about: it tries to split on paragraph breaks first, then
sentences, then words, only falling back to a hard character cut if it
has to. That tends to keep financial statements/sentences intact more
often than a naive fixed-size splitter.

Chunk size and overlap are NOT claimed to be universally optimal —
they're a reasonable starting point (see DEFAULT_CHUNK_SIZE below) to
be tuned later using the retrieval evaluation in Phase 7.
"""

import uuid

from langchain_text_splitters import RecursiveCharacterTextSplitter

# Starting point, not a claimed-optimal value — see module docstring.
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 150


def create_chunks(
    pages: list[dict],
    company: str,
    year: int,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[dict]:
    """
    Split a list of (already-cleaned) pages into chunks with full
    source metadata attached.

    Args:
        pages: List of page dicts from pdf_parser.parse_pdf(), after
            each page's "text" has been run through clean_text(). Each
            dict must have "document_name", "page_number", "text".
        company: Company name or ticker this document belongs to,
            e.g. "Apple" or "AAPL". Attached to every chunk so
            retrieval/filtering can work per-company later.
        year: Fiscal year this document covers, e.g. 2024.
        chunk_size: Target chunk length in characters.
        chunk_overlap: Character overlap between consecutive chunks,
            so a sentence split across a chunk boundary isn't lost
            from both sides.

    Returns:
        A list of chunk dicts:
            {
                "chunk_id": "aapl_2024_10k.pdf_p10_c0",
                "document_name": "aapl_2024_10k.pdf",
                "page_number": 10,
                "text": "...",
                "company": "AAPL",
                "year": 2024,
            }
        Pages with no text (blank pages) produce zero chunks — there's
        nothing to embed.

    Raises:
        ValueError: If chunk_overlap >= chunk_size (the splitter can't
            make progress in that case).
    """
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be smaller than "
            f"chunk_size ({chunk_size})."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        # Try paragraph breaks, then lines, then sentences, then words,
        # before falling back to a hard character cut.
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    all_chunks = []
    for page in pages:
        page_text = page["text"]
        if not page_text:
            continue

        page_chunks = splitter.split_text(page_text)
        for chunk_index, chunk_text in enumerate(page_chunks):
            chunk_id = _make_chunk_id(page["document_name"], page["page_number"], chunk_index)
            all_chunks.append({
                "chunk_id": chunk_id,
                "document_name": page["document_name"],
                "page_number": page["page_number"],
                "text": chunk_text,
                "company": company,
                "year": year,
            })

    return all_chunks


def _make_chunk_id(document_name: str, page_number: int, chunk_index: int) -> str:
    """
    Build a stable, human-readable chunk ID: <document_name>_p<page>_c<index>

    Human-readable IDs (vs. a random UUID) make debugging retrieval far
    easier — you can tell where a chunk came from just by reading its ID.
    """
    return f"{document_name}_p{page_number}_c{chunk_index}"


def make_uuid_chunk_id() -> str:
    """
    Alternative chunk-ID generator using a random UUID, kept available
    for callers (e.g. ChromaDB in Phase 3) that specifically need
    globally-unique IDs rather than human-readable ones.
    """
    return str(uuid.uuid4())
