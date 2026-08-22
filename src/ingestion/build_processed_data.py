"""
build_processed_data.py

Phase 2 entry point. Orchestrates the pipeline for every PDF in
data/raw/:

    load PDF -> extract pages -> clean text -> chunk -> save JSON

This does NOT touch embeddings or ChromaDB — that's Phase 3. The
output of this script is one JSON file per PDF in data/processed/,
which Phase 3 will read in and embed.

Usage:
    python -m src.ingestion.build_processed_data
    python -m src.ingestion.build_processed_data --raw-dir data/raw --out-dir data/processed
"""

import argparse
import json
import sys
from pathlib import Path

# Allow running as a script (python src/ingestion/build_processed_data.py)
# as well as as a module (python -m src.ingestion.build_processed_data).
sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.parsing.pdf_parser import parse_pdf, parse_filename
from src.parsing.text_cleaner import clean_text
from src.chunking.chunker import create_chunks


def process_single_pdf(pdf_path: Path) -> list[dict]:
    """
    Run one PDF through parse -> clean -> chunk.

    Args:
        pdf_path: Path to a single PDF file, expected to follow the
            <ticker>_<year>_10k.pdf naming convention from
            data/raw/DATASET_SOURCES.md.

    Returns:
        List of chunk dicts (see chunker.create_chunks() for the shape).

    Raises:
        ValueError: If the company/year can't be parsed from the
            filename — we refuse to guess and silently attach wrong
            metadata to every chunk.
    """
    company, year = parse_filename(pdf_path.name)
    if company is None or year is None:
        raise ValueError(
            f"Could not parse company/year from filename '{pdf_path.name}'. "
            f"Expected the pattern <ticker>_<year>_10k.pdf, e.g. 'aapl_2024_10k.pdf'."
        )

    pages = parse_pdf(str(pdf_path), backend="pypdf")

    cleaned_pages = [
        {**page, "text": clean_text(page["text"])}
        for page in pages
    ]

    chunks = create_chunks(cleaned_pages, company=company, year=year)
    return chunks


def process_all_pdfs(raw_dir: Path, out_dir: Path) -> dict[str, int]:
    """
    Process every *.pdf in raw_dir and write one JSON file of chunks
    per PDF into out_dir.

    Args:
        raw_dir: Directory containing source PDFs (data/raw).
        out_dir: Directory to write <stem>_chunks.json files into
            (data/processed). Created if it doesn't exist.

    Returns:
        A dict mapping each processed filename to the number of chunks
        produced, e.g. {"aapl_2024_10k.pdf": 812}. Files that failed
        to process are omitted and the failure is printed, not
        silently swallowed.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_paths = sorted(raw_dir.glob("*.pdf"))

    if not pdf_paths:
        print(f"No PDFs found in {raw_dir}. See data/raw/DATASET_SOURCES.md "
              f"for download links and the required naming convention.")
        return {}

    results = {}
    for pdf_path in pdf_paths:
        print(f"Processing {pdf_path.name} ...")
        try:
            chunks = process_single_pdf(pdf_path)
        except (ValueError, FileNotFoundError) as e:
            print(f"  SKIPPED: {e}")
            continue

        out_path = out_dir / f"{pdf_path.stem}_chunks.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(chunks, f, indent=2, ensure_ascii=False)

        results[pdf_path.name] = len(chunks)
        print(f"  {len(chunks)} chunks -> {out_path}")

    return results


def main():
    parser = argparse.ArgumentParser(description="Parse, clean, and chunk the raw PDFs.")
    parser.add_argument("--raw-dir", default="data/raw", help="Directory of source PDFs.")
    parser.add_argument("--out-dir", default="data/processed", help="Directory for output JSON.")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[2]
    raw_dir = project_root / args.raw_dir
    out_dir = project_root / args.out_dir

    results = process_all_pdfs(raw_dir, out_dir)

    print("\n=== Summary ===")
    total_chunks = sum(results.values())
    for filename, count in results.items():
        print(f"  {filename}: {count} chunks")
    print(f"Total: {len(results)} documents, {total_chunks} chunks")


if __name__ == "__main__":
    main()
