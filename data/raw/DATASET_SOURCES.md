# Knowledge Base — Dataset Inventory (Phase 1)

This is the **financial reports knowledge base** (separate from the FinQA
evaluation dataset — see `data/evaluation/FINQA_NOTES.md`).

Per the project spec: 5 companies, 5–8 documents total, downloaded once and
kept in `data/raw/` (git-ignored — do not commit large PDFs to GitHub).

## Companies (initial 5)

| # | Company    | Ticker | CIK (SEC EDGAR) | Filing type |
|---|------------|--------|------------------|-------------|
| 1 | Apple Inc. | AAPL   | 0000320193       | 10-K (Annual Report) |
| 2 | Microsoft Corporation | MSFT | 0000789019 | 10-K (Annual Report) |
| 3 | Amazon.com, Inc. | AMZN | 0001018724 | 10-K (Annual Report) |
| 4 | Tesla, Inc. | TSLA | 0001318605 | 10-K (Annual Report) |
| 5 | Alphabet Inc. | GOOGL | 0001652044 | 10-K (Annual Report) |

All CIKs verified against SEC EDGAR full-text search on 2026-08-19.

## Official filing index pages (verified, most recent 10-K on file at time of writing)

These are SEC EDGAR **filing index** pages — the authoritative, free,
public source. Each index page links to the actual 10-K document
(`.htm`) and all exhibits.

- **Apple (FY2024, filed 2024-11-01):**
  https://www.sec.gov/Archives/edgar/data/320193/000032019324000123/0000320193-24-000123-index.htm
- **Microsoft (FY2024, filed 2024-07-30):**
  https://www.sec.gov/Archives/edgar/data/789019/000095017024087843/0000950170-24-087843-index.htm
  (a newer FY2025 10-K also exists — see the company's EDGAR page below)
- **Amazon (FY2024, filed 2025-02-06):**
  https://www.sec.gov/Archives/edgar/data/1018724/000101872425000004/0001018724-25-000004-index.htm
- **Tesla (FY2024, filed 2025-01-30):**
  https://www.sec.gov/Archives/edgar/data/1318605/000162828025003063/0001628280-25-003063-index.htm
- **Alphabet:** browse and pick the latest 10-K from the company's EDGAR
  filing list (index link intentionally not hard-pinned — always take the
  most recent 10-K shown here):
  https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=0001652044&type=10-K

### General/live browsing (recommended — filings get superseded)

Because a newer 10-K may have been filed since this document was written,
prefer browsing each company's live filing list and picking the most
recent **10-K** (not 10-Q):

```
https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=<CIK>&type=10-K&dateb=&owner=include&count=10
```

Substitute the CIK from the table above.

### Getting a clean PDF

SEC EDGAR primarily serves filings as `.htm`. Two easy ways to get a PDF
for the pipeline:

1. Open the `.htm` 10-K document from the index page above and use your
   browser's "Print → Save as PDF".
2. Use each company's investor-relations site, which usually publishes the
   same annual report as a native PDF (e.g. `investor.apple.com`,
   `microsoft.com/investor`, `ir.aboutamazon.com`, `ir.tesla.com`,
   `abc.xyz/investor`). Cross-check the fiscal year against the EDGAR
   filing before using it.

## Target initial document count: 5–8 PDFs

Start with **one 10-K per company (5 PDFs)**. If you want 6–8 documents for
more retrieval variety, add one additional filing (e.g. a second fiscal
year for one or two companies, clearly named so `company`/`year` metadata
stays unambiguous).

## Naming convention (used by the Phase 2 parser)

```
data/raw/<ticker>_<fiscal_year>_10k.pdf
```

Example: `data/raw/aapl_2024_10k.pdf`, `data/raw/msft_2024_10k.pdf`

This repo's sandbox has no network access, so the actual PDF downloads
must be done on your machine — the commands below assume you're running
locally with internet access.

```bash
mkdir -p data/raw
# then manually save each PDF using the links above with the naming
# convention shown, e.g.:
#   data/raw/aapl_2024_10k.pdf
#   data/raw/msft_2024_10k.pdf
#   data/raw/amzn_2024_10k.pdf
#   data/raw/tsla_2024_10k.pdf
#   data/raw/googl_2024_10k.pdf
```

## Dataset inventory tracker

Fill this in as you download files — this becomes `data/raw/inventory.csv`
in Phase 2 once the parser can read page counts automatically.

| File | Company | Ticker | Fiscal Year | Filed Date | Pages | Downloaded? |
|------|---------|--------|-------------|------------|-------|-------------|
| aapl_2024_10k.pdf | Apple Inc. | AAPL | 2024 | 2024-11-01 | TBD | ☐ |
| msft_2024_10k.pdf | Microsoft Corporation | MSFT | 2024 | 2024-07-30 | TBD | ☐ |
| amzn_2024_10k.pdf | Amazon.com, Inc. | AMZN | 2024 | 2025-02-06 | TBD | ☐ |
| tsla_2024_10k.pdf | Tesla, Inc. | TSLA | 2024 | 2025-01-30 | TBD | ☐ |
| googl_2024_10k.pdf | Alphabet Inc. | GOOGL | 2024 | TBD (check EDGAR) | TBD | ☐ |
