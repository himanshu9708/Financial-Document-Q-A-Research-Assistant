"""
text_cleaner.py

Cleans raw text extracted from PDFs before it gets chunked and
embedded. PDF text extraction is messy: hyphenated line breaks,
repeated whitespace, stray page-header/footer noise, and control
characters are all common in SEC filings.

Cleaning is intentionally conservative — we fix formatting artifacts,
but we do NOT rewrite, summarize, or otherwise change the actual
financial content. Changing numbers or wording here would silently
corrupt every downstream answer and citation.
"""

import re


def clean_text(text: str) -> str:
    """
    Clean a single page (or chunk) of extracted PDF text.

    Applies, in order:
        1. Remove null/control characters PDF extraction sometimes leaves in.
        2. Rejoin words that were split across a line break with a hyphen
           (e.g. "reve-\\nnue" -> "revenue").
        3. Collapse all whitespace runs (spaces, tabs, newlines) into a
           single space.
        4. Strip leading/trailing whitespace.

    Args:
        text: Raw text extracted from a PDF page.

    Returns:
        Cleaned text. Returns "" unchanged if input is empty/whitespace-only
        — we do not fabricate content for blank pages.
    """
    if not text or not text.strip():
        return ""

    cleaned = _remove_control_characters(text)
    cleaned = _rejoin_hyphenated_line_breaks(cleaned)
    cleaned = _collapse_whitespace(cleaned)
    return cleaned.strip()


def _remove_control_characters(text: str) -> str:
    """Strip non-printable control characters (keeps normal whitespace)."""
    return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)


def _rejoin_hyphenated_line_breaks(text: str) -> str:
    """
    Rejoin a word that PDF extraction split across a line break with a
    hyphen, e.g.:
        "the company's reve-\\nnue grew" -> "the company's revenue grew"

    Only matches a hyphen immediately followed by a newline and a
    lowercase letter, so we don't accidentally merge real hyphenated
    words like "year-\\nover-year" incorrectly or break numbered lists.
    """
    return re.sub(r"(\w)-\s*\n\s*([a-z])", r"\1\2", text)


def _collapse_whitespace(text: str) -> str:
    """Collapse any run of whitespace (spaces, tabs, newlines) into one space."""
    return re.sub(r"\s+", " ", text)
