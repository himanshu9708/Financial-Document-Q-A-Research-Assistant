from pathlib import Path
import requests

# Create raw directory
raw_dir = Path("raw")
raw_dir.mkdir(parents=True, exist_ok=True)

# SEC filings to download
files = [
    {
        "file": "aapl_2025_10k.htm",
        "url": "https://www.sec.gov/Archives/edgar/data/320193/000032019325000079/aapl-20250927.htm",
    },
    {
        "file": "msft_2026_10k.htm",
        "url": "https://www.sec.gov/Archives/edgar/data/789019/000119312526323660/msft-20260630.htm",
    },
    {
        "file": "amzn_2025_10k.htm",
        "url": "https://www.sec.gov/Archives/edgar/data/1018724/000101872426000004/amzn-20251231.htm",
    },
    {
        "file": "tsla_2025_10k.htm",
        "url": "https://www.sec.gov/Archives/edgar/data/1318605/000162828026003952/tsla-20251231.htm",
    },
    {
        "file": "googl_2025_10k.htm",
        "url": "https://www.sec.gov/Archives/edgar/data/1652044/000165204426000018/goog-20251231.htm",
    },
]

# SEC recommends identifying your application with a User-Agent
headers = {
    "User-Agent": "Your Name your.email@example.com"
}

for item in files:
    output_path = raw_dir / item["file"]

    try:
        print(f"Downloading {item['file']}...")

        response = requests.get(
            item["url"],
            headers=headers,
            timeout=60
        )
        response.raise_for_status()

        output_path.write_bytes(response.content)

        print(f"Saved: {output_path}")

    except requests.RequestException as e:
        print(f"Failed to download {item['file']}: {e}")

print("\nDownload complete.")