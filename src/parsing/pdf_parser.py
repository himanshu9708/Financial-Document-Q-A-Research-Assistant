"""
pdf_parser.py

Extracts text from a PDF, page by page, and attaches source metadata
(document name, page number) to every page. Nothing downstream is
allowed to lose the page number — it's what makes citations possible
later (Phase 6).

Two backends are supported:
  - pypdf      (pure Python, always available, used as the default)
  - PyMuPDF    (faster and often better text extraction; optional)

Both return the exact same output shape, so the rest of the pipeline
doesn't care which one produced it.
"""

from pathlib import Path
from typing import Optional

from pypdf import PdfReader
from pypdf.errors import PdfReadError

try:
    import fitz  # PyMuPDF
    PYMUPDF_AVAILABLE = True
except ImportError:
    PYMUPDF_AVAILABLE = False


def parse_pdf(pdf_path: str, backend: str = "pypdf") -> list[dict]:
    """
    Extract text from every page of a PDF, keeping page numbers and
    the source document name attached to each page.

    Args:
        pdf_path: Path to the PDF file.
        backend: Which extraction library to use — "pypdf" (default,
            always available) or "pymupdf" (optional, faster/cleaner
            text on some PDFs; requires `pip install pymupdf`).

    Returns:
        A list of dicts, one per page, each shaped like:
            {
                "document_name": "aapl_2024_10k.pdf",
                "page_number": 10,   # 1-indexed, matches what a human
                                     # reader would call "page 10"
                "text": "...",
            }
        Empty pages (no extractable text) are still included with
        text="" — we never silently drop a page number.

    Raises:
        FileNotFoundError: If pdf_path does not exist.
        ValueError: If backend is not "pypdf" or "pymupdf", or if
            "pymupdf" is requested but not installed.
        PdfReadError: If the file exists but is not a valid/readable PDF.
    """
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    if backend == "pypdf":
        return _parse_with_pypdf(path)
    elif backend == "pymupdf":
        if not PYMUPDF_AVAILABLE:
            raise ValueError(
                "backend='pymupdf' was requested but PyMuPDF is not "
                "installed. Run: pip install pymupdf"
            )
        return _parse_with_pymupdf(path)
    else:
        raise ValueError(f"Unknown backend '{backend}'. Use 'pypdf' or 'pymupdf'.")


def _parse_with_pypdf(path: Path) -> list[dict]:
    """Extract text using pypdf. See parse_pdf() for the return shape."""
    try:
        reader = PdfReader(str(path))
    except PdfReadError as e:
        raise PdfReadError(f"Could not read '{path.name}' as a PDF: {e}") from e

    if len(reader.pages) == 0:
        raise ValueError(f"'{path.name}' has no pages — likely an empty/corrupt PDF.")

    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        pages.append({
            "document_name": path.name,
            "page_number": i + 1,
            "text": text,
        })
    return pages


def _parse_with_pymupdf(path: Path) -> list[dict]:
    """Extract text using PyMuPDF. See parse_pdf() for the return shape."""
    doc = fitz.open(str(path))
    if doc.page_count == 0:
        raise ValueError(f"'{path.name}' has no pages — likely an empty/corrupt PDF.")

    pages = []
    for i, page in enumerate(doc):
        text = page.get_text() or ""
        pages.append({
            "document_name": path.name,
            "page_number": i + 1,
            "text": text,
        })
    doc.close()
    return pages


def parse_filename(document_name: str) -> tuple[Optional[str], Optional[int]]:
    """
    Extract company ticker and fiscal year from a filename that follows
    this project's naming convention: <ticker>_<year>_10k.pdf

    Args:
        document_name: e.g. "aapl_2024_10k.pdf"

    Returns:
        A (ticker, year) tuple, e.g. ("AAPL", 2024). Either element is
        None if it couldn't be parsed — callers should handle that
        rather than assume it always succeeds (user-uploaded files in
        Phase 9 won't follow this convention).
    """
    stem = Path(document_name).stem  # "aapl_2024_10k"
    parts = stem.split("_")

    ticker = parts[0].upper() if len(parts) >= 1 and parts[0].isalpha() else None

    year = None
    for part in parts:
        if part.isdigit() and len(part) == 4:
            year = int(part)
            break

    return ticker, year
