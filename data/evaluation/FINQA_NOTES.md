# FinQA — Evaluation Dataset (Phase 1 notes)

FinQA is used **only for evaluation** (retrieval quality, numerical
reasoning, answer correctness). It is a separate concept from the
knowledge-base PDFs in `data/raw/` — see section 7 of the master prompt.

```
Financial Reports (data/raw/)  --> feeds -->  YOUR RAG SYSTEM
FinQA (data/evaluation/)       --> feeds -->  EVALUATION OF your RAG system
```

## What FinQA is

FinQA is a public benchmark of question–answer pairs written by financial
experts over S&P 500 earnings reports, each paired with:
- the supporting text/table evidence,
- a reasoning program (the arithmetic steps),
- the final numeric/textual answer.

Source paper: *"FinQA: A Dataset of Numerical Reasoning over Financial
Data"* (Chen et al., EMNLP 2021).

## Where to get it

> **Update (Phase 7):** Phase 1's placeholder pointed at
> `dreamerdeo/finqa` on the Hugging Face Hub. While building the
> actual loader, that dataset's page had no accessible dataset card or
> loading script to confirm against, so we use `ibm-research/finqa`
> instead — it wraps the same original FinQA release with a working
> `datasets` loading script (confirmed by reading
> https://huggingface.co/datasets/ibm-research/finqa/blob/main/finqa.py
> directly), so the exact fields below are verified, not guessed.

The dataset is hosted on the Hugging Face Hub:

```
https://huggingface.co/datasets/ibm-research/finqa
```

and the original GitHub repository:

```
https://github.com/czyssrs/FinQA
```

We load it in `src/evaluation/finqa_loader.py` with:

```python
from datasets import load_dataset
finqa = load_dataset("ibm-research/finqa", split="validation")
```

This requires network access and is **not** run in Phase 1 — it belongs to
Phase 7 (Evaluation), once retrieval and RAG actually exist to evaluate.

## Confirmed schema (per row)

```
id            -- unique example id, e.g. "ADI/2009/page_49.pdf-2"
pre_text      -- list[str], the report text before the table
post_text     -- list[str], the report text after the table
table         -- list[list[str]], the report table, row by row
question      -- str, the question
answer        -- str, the gold answer (may be empty in some rows)
final_result  -- str, the gold execution result (always present -- use this
                 over "answer" as the reference answer)
program_re    -- str, the reasoning program (not used by this project)
gold_inds     -- list[str], the exact supporting text spans / table rows
```

## Important distinction for this project

- FinQA's own source documents (S&P 500 filings it was built from) are
  **not** the same PDFs as our 5-company knowledge base, and generally
  won't overlap exactly.
- We will NOT claim FinQA questions were answered by retrieving from our
  specific `data/raw/` PDFs unless the underlying company/report actually
  matches. Where it doesn't match, FinQA is used to evaluate the pipeline's
  general numerical-reasoning and retrieval behavior on financial text, not
  to validate answers against our specific 5-company knowledge base.
- Any FinQA subset selection, sampling, and scoring will be documented with
  actual code and actual results in Phase 7 — no fabricated metrics.

## Status

Loader implemented in `src/evaluation/finqa_loader.py`
(`load_finqa_examples()`). Retrieval evaluation
(`src/evaluation/retrieval_eval.py`) and RAG evaluation via RAGAS
(`src/evaluation/ragas_eval.py`) are implemented in Phase 7 — see
`tests/test_phase7_evaluation.py` for how they're exercised, and run
them yourself (`pytest tests/test_phase7_evaluation.py -v`) to get
real numbers for your own environment; none are hard-coded here.
