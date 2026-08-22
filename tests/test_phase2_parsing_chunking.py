"""
tests/test_phase2_parsing_chunking.py

Basic tests for Phase 2 (parsing, cleaning, chunking). Run with:
    pytest tests/test_phase2_parsing_chunking.py -v

These don't require a real 10-K — a tiny synthetic PDF is generated
on the fly with reportlab (already in requirements.txt-adjacent tools;
if you don't have reportlab, `pip install reportlab` just for testing).
"""

import sys
from pathlib import Path

import pytest

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.parsing.pdf_parser import parse_pdf, parse_filename
from src.parsing.text_cleaner import clean_text
from src.chunking.chunker import create_chunks


@pytest.fixture(scope="module")
def sample_pdf_path(tmp_path_factory):
    """Builds a tiny 2-page PDF for parser tests."""
    reportlab_canvas = pytest.importorskip("reportlab.pdfgen.canvas")
    from reportlab.lib.pagesizes import letter

    pdf_dir = tmp_path_factory.mktemp("pdfs")
    pdf_path = pdf_dir / "test_2024_10k.pdf"

    c = reportlab_canvas.Canvas(str(pdf_path), pagesize=letter)
    c.drawString(50, 750, "Revenue grew twenty percent year over year.")
    c.showPage()
    c.drawString(50, 750, "Net income was one billion dollars.")
    c.showPage()
    c.save()
    return pdf_path


def test_parse_pdf_returns_one_entry_per_page(sample_pdf_path):
    pages = parse_pdf(str(sample_pdf_path))
    assert len(pages) == 2
    assert pages[0]["page_number"] == 1
    assert pages[1]["page_number"] == 2
    assert pages[0]["document_name"] == "test_2024_10k.pdf"


def test_parse_pdf_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        parse_pdf("does/not/exist.pdf")


def test_parse_filename_extracts_ticker_and_year():
    ticker, year = parse_filename("aapl_2024_10k.pdf")
    assert ticker == "AAPL"
    assert year == 2024


def test_parse_filename_handles_unexpected_pattern():
    ticker, year = parse_filename("some_random_upload.pdf")
    # Year specifically must be None — that's what build_processed_data
    # checks before trusting the metadata.
    assert year is None


def test_clean_text_rejoins_hyphenated_line_breaks():
    raw = "The company's reve-\nnue increased this year."
    assert clean_text(raw) == "The company's revenue increased this year."


def test_clean_text_collapses_whitespace():
    raw = "Too    much   \n\n  whitespace"
    assert clean_text(raw) == "Too much whitespace"


def test_clean_text_empty_input_returns_empty_string():
    assert clean_text("") == ""
    assert clean_text("   \n  ") == ""


def test_create_chunks_attaches_full_metadata():
    pages = [{"document_name": "aapl_2024_10k.pdf", "page_number": 5, "text": "Some financial text here."}]
    chunks = create_chunks(pages, company="AAPL", year=2024, chunk_size=1000, chunk_overlap=100)

    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk["document_name"] == "aapl_2024_10k.pdf"
    assert chunk["page_number"] == 5
    assert chunk["company"] == "AAPL"
    assert chunk["year"] == 2024
    assert chunk["chunk_id"] == "aapl_2024_10k.pdf_p5_c0"
    assert chunk["text"] == "Some financial text here."


def test_create_chunks_skips_blank_pages():
    pages = [
        {"document_name": "x.pdf", "page_number": 1, "text": "Real content."},
        {"document_name": "x.pdf", "page_number": 2, "text": ""},
    ]
    chunks = create_chunks(pages, company="X", year=2024)
    assert len(chunks) == 1
    assert chunks[0]["page_number"] == 1


def test_create_chunks_rejects_overlap_gte_chunk_size():
    pages = [{"document_name": "x.pdf", "page_number": 1, "text": "hello world"}]
    with pytest.raises(ValueError):
        create_chunks(pages, company="X", year=2024, chunk_size=50, chunk_overlap=50)
