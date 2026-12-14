"""Package a read-only demo from an explicit allowlist. Never copy secrets or databases."""

import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
reports = ("amzn_2025_10k", "googl_2025_10k")


def build():
    output = HERE / "FinDesk-demo.zip"
    with ZipFile(output.with_suffix(".tmp"), "w", ZIP_DEFLATED) as archive:
        for name in ("demo.py", "requirements.txt", "README.md"):
            archive.write(HERE / name, name)
        archive.write(ROOT / ".streamlit/config.toml", ".streamlit/config.toml")
        archive.write(ROOT / "app/findesk.css", "findesk.css")
        archive.write(ROOT / "LICENSE", "LICENSE")
        archive.writestr(
            "reader.py",
            (ROOT / "app/reader.py")
            .read_text()
            .replace(
                "from src.ingestion.document_manager import valid_pdf",
                "from pdf_names import valid_pdf",
            ),
        )
        archive.write(HERE / "pdf_names.py", "pdf_names.py")
        archive.writestr(".gitignore", ".env*\n.streamlit/secrets.toml\n__pycache__/\n")
        for report in reports:
            name = report + ".pdf"
            pdf = ROOT / "data/raw" / name
            chunks = ROOT / "data/processed" / (report + "_chunks.json")
            if pdf.is_symlink() or chunks.is_symlink():
                raise ValueError("Expected ordinary report files")
            rows = json.loads(chunks.read_text())
            if not rows or any(c["document_name"] != name for c in rows):
                raise ValueError(f"Invalid chunks for {name}")
            archive.write(pdf, "data/raw/" + name)
            archive.writestr(
                report + ".json",
                json.dumps(
                    [{"page": c["page_number"], "text": c["text"]} for c in rows]
                ),
            )
    output.with_suffix(".tmp").replace(output)
    print(output)


if __name__ == "__main__":
    build()
