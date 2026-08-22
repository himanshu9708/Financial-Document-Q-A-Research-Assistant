from pathlib import Path
from playwright.sync_api import sync_playwright

# Project root = location of this Python script
BASE_DIR = Path(__file__).resolve().parent

# Correct input/output directories
raw_dir = BASE_DIR / "data" / "raw"
pdf_dir = BASE_DIR / "data" / "raw"

# Create PDF directory if it doesn't exist
pdf_dir.mkdir(parents=True, exist_ok=True)

# Find all .htm files
html_files = list(raw_dir.glob("*.htm"))

print(f"Looking in: {raw_dir}")
print(f"Found {len(html_files)} .htm files")

if not html_files:
    raise FileNotFoundError(
        f"No .htm files found in {raw_dir}"
    )

with sync_playwright() as p:

    # Use your already installed Google Chrome
    browser = p.chromium.launch(
        channel="chrome",
        headless=True
    )

    for html_file in html_files:

        pdf_file = pdf_dir / f"{html_file.stem}.pdf"

        print(f"\nConverting: {html_file.name}")

        page = browser.new_page()

        # Open local .htm file
        page.goto(
            html_file.resolve().as_uri(),
            wait_until="load",
            timeout=120000
        )

        # Save as PDF
        page.pdf(
            path=str(pdf_file),
            format="A4",
            print_background=True,
            margin={
                "top": "15mm",
                "bottom": "15mm",
                "left": "15mm",
                "right": "15mm",
            }
        )

        page.close()

        print(f"✓ Saved: {pdf_file}")

    browser.close()

print("\nConversion complete!")