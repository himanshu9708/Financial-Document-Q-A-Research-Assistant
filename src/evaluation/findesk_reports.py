"""Run from the repository root with python -m src.evaluation.findesk_reports.

Default mode uses only local report retrieval. --answers additionally sends
questions, excerpts and answers to the configured Groq model and RAGAS judge.
"""

import argparse
import csv
import json
import re
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from src.embeddings.embedder import load_embedding_model
from src.parsing.pdf_parser import parse_pdf
from src.parsing.text_cleaner import clean_text
from src.chunking.chunker import create_chunks
from src.retrieval.vector_store import (
    get_chroma_client,
    get_or_create_collection,
    index_chunks,
)
from src.retrieval.bm25_retriever import build_bm25_index
from src.retrieval.hybrid_retriever import hybrid_search
from src.reranking.flashrank_reranker import load_reranker, rerank_chunks

names = ["Amazon", "Alphabet"]
metrics = [
    "revenue",
    "operating income",
    "net income",
    "sales and marketing expense",
    "general and administrative expense",
    "income before income taxes",
    "total assets",
    "cash and cash equivalents",
    "marketable securities",
    "total current assets",
    "goodwill",
    "accounts payable",
    "total current liabilities",
    "long-term debt",
    "net property and equipment",
]
values = [
    [
        716924,
        79975,
        77670,
        47129,
        11172,
        97311,
        818042,
        86810,
        36219,
        229083,
        23273,
        121909,
        218005,
        65648,
        357025,
    ],
    [
        402836,
        129039,
        132170,
        28693,
        21482,
        158826,
        595281,
        30708,
        96135,
        206038,
        33380,
        12200,
        102745,
        46547,
        246597,
    ],
]


def fact(i, j):
    return (["amzn", "googl"][i], ([59, 65] if j < 6 else [61, 64])[i], values[i][j])


cases = []
for i, name in enumerate(names):
    for j, metric in enumerate(metrics):
        cases.append(
            (
                name,
                f"What was {name}'s FY2025 {metric} in millions of dollars?",
                values[i][j],
                [fact(i, j)],
            )
        )
    for label, a, b, k in [
        ("operating margin (%)", 1, 0, 100),
        ("net profit margin (%)", 2, 0, 100),
        ("current ratio", 9, 12, 1),
        ("long-term debt as a percentage of total assets", 13, 6, 100),
        ("sales and marketing expense as a percentage of revenue", 3, 0, 100),
    ]:
        cases.append(
            (
                "Calculation",
                f"What was {name}'s FY2025 {label}?",
                round(values[i][a] * k / values[i][b], 2),
                [fact(i, a), fact(i, b)],
            )
        )
for j in [0, 1, 2, 6, 13]:
    cases.append(
        (
            "Comparison",
            f"Which company had higher FY2025 {metrics[j]}, Amazon or Alphabet, and by how many million dollars?",
            names[int(values[1][j] > values[0][j])]
            + " by "
            + str(abs(values[0][j] - values[1][j])),
            [fact(i, j) for i in range(2)],
        )
    )
for q in [
    "Amazon revenue",
    "Alphabet net income",
    "Amazon operating income",
    "Alphabet total assets",
    "Amazon long-term debt",
]:
    cases.append(
        ("Unanswerable", "What was the actual FY2030 " + q + "?", "Not available", [])
    )


def hit(c, ref):
    f, p, v = ref
    return c["document_name"].startswith(f) and re.search(
        r"(?<!\d)" + str(v) + r"(?!\d)", c["text"].replace(",", "")
    )


def retrieval(db, m, r, bm, output):
    with output.open("w", newline="", encoding="utf8") as out:
        w = csv.writer(out)
        w.writerow(
            [
                "type",
                "question",
                "reference",
                "evidence (PDF page and USD millions)",
                "hybrid hits@6",
                "reranked hits@6",
                "all inputs@5",
                "first hit rank@6",
                "retrieval ms",
                "retrieved PDF pages",
            ]
        )
        for t, q, ans, refs in cases:
            start = time.perf_counter()
            h = hybrid_search(
                q,
                db,
                bm,
                embedding_model=m,
                top_k=30,
                candidate_pool_size=30,
                companies=["AMAZON", "ALPHABET"],
            )
            rr = rerank_chunks(q, h, ranker=r, top_k=6)
            elapsed = round((time.perf_counter() - start) * 1000)

            def count(rows):
                return sum(any(hit(c, x) for c in rows) for x in refs)

            ranks = [i for i, c in enumerate(rr, 1) if count([c])]
            scores = (
                [
                    count(h[:6]),
                    count(rr),
                    int(count(rr[:5]) == len(refs)),
                    min(ranks, default=0),
                ]
                if refs
                else [""] * 4
            )
            w.writerow(
                [
                    t,
                    q,
                    ans,
                    "; ".join(f"{f} p{p} {v}" for f, p, v in refs),
                    *scores,
                    elapsed,
                    " ".join(
                        c["document_name"][:4] + str(c["page_number"]) for c in rr
                    ),
                ]
            )
            out.flush()


def checkpoint(output):
    path = output / "answers.jsonl"
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows) > len(cases) or any(
        row["question"] != q
        or row["ground_truth"] != str(ref)
        or row["category"] != kind
        for row, (kind, q, ref, _) in zip(rows, cases)
    ):
        raise ValueError("Checkpoint differs from the current questions. Use --fresh.")
    return rows


def answers(db, m, r, bm, llm, output):
    from src.generation.rag_chain import answer_question

    records = checkpoint(output)
    with (output / "answers.jsonl").open("a", encoding="utf8") as stream:
        for kind, question, reference, _ in cases[len(records) :]:
            print(f"Answer {len(records)+1}/{len(cases)}", flush=True)
            result = answer_question(
                question,
                db,
                bm,
                llm=llm,
                embedding_model=m,
                reranker=r,
                companies=["AMAZON", "ALPHABET"],
                verify_evidence=True,
                final_top_k=6,
            )
            row = dict(
                question=question,
                ground_truth=str(reference),
                answer=result["answer"],
                contexts=[c["text"] for c in result["retrieved_chunks"]],
            )
            stream.write(
                json.dumps(
                    dict(**row, category=kind, verified=result["evidence_supported"])
                )
                + "\n"
            )
            stream.flush()
            records.append(dict(**row, category=kind))
    score(output, llm)


def score(output, llm):
    from datasets import Dataset
    from ragas import evaluate
    from ragas.run_config import RunConfig
    from src.evaluation.ragas_eval import (
        DEFAULT_METRICS,
        DEFAULT_EMBEDDING_MODEL_NAME,
        HuggingFaceEmbeddings,
        LangchainEmbeddingsWrapper,
        LangchainLLMWrapper,
    )
    import pandas as pd

    records = [row for row in checkpoint(output) if row["category"] != "Unanswerable"]
    config = RunConfig(max_workers=1, max_retries=1, timeout=600)
    judge = LangchainLLMWrapper(llm, run_config=config)
    embeddings = LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(model_name=DEFAULT_EMBEDDING_MODEL_NAME)
    )
    path = output / "ragas.csv"
    scores = pd.read_csv(path).to_dict("records") if path.exists() else []
    if len(scores) > len(records) or any(
        a["question"] != b["question"] for a, b in zip(scores, records)
    ):
        raise ValueError("RAGAS checkpoint mismatch")
    for row in records[len(scores) :]:
        print(f"Scoring {len(scores)+1}/{len(records)}", flush=True)
        sample = {
            key: row[key] for key in ("question", "answer", "contexts", "ground_truth")
        }
        result = evaluate(
            Dataset.from_list([sample]),
            metrics=DEFAULT_METRICS,
            llm=judge,
            embeddings=embeddings,
            run_config=config,
            raise_exceptions=True,
            show_progress=False,
        ).to_pandas()
        scores.extend(result.to_dict("records"))
        tmp = path.with_suffix(".tmp")
        pd.DataFrame(scores).to_csv(tmp, index=False)
        tmp.replace(path)
    print(pd.DataFrame(scores).select_dtypes(include="number").agg(["mean", "count"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--answers", action="store_true")
    parser.add_argument(
        "--fresh", action="store_true", help="Ignore existing answer checkpoints"
    )
    args = parser.parse_args()
    base = Path("data/evaluation")
    output = base / time.strftime("findesk_%Y%m%d_%H%M%S")
    if args.answers:
        from dotenv import load_dotenv
        from src.generation.llm import DEFAULT_MODEL_NAME, DEFAULT_TEMPERATURE
        from src.evaluation.groq_retry import EvaluationGroq

        load_dotenv()
        llm = EvaluationGroq(
            model=DEFAULT_MODEL_NAME, temperature=DEFAULT_TEMPERATURE, max_retries=0
        )
        prior = sorted(base.glob("findesk_*/answers.jsonl"))
        if prior and not args.fresh:
            output = prior[-1].parent
            for ticker in ("amzn", "googl"):
                if (
                    Path(f"data/raw/{ticker}_2025_10k.pdf").stat().st_mtime
                    > prior[-1].stat().st_mtime
                ):
                    raise ValueError(
                        "PDF changed since checkpoint. Run --answers --fresh."
                    )
        saved = len(checkpoint(output))
        print(f"{output}: {saved}/{len(cases)} answers saved", flush=True)
        if saved == len(cases):
            return score(output, llm)
    output.mkdir(parents=True, exist_ok=True)
    print(output)
    with TemporaryDirectory() as directory:
        db = get_or_create_collection(get_chroma_client(directory))
        m = load_embedding_model()
        r = load_reranker()
        chunks = []
        for ticker, company in zip(["amzn", "googl"], ["AMAZON", "ALPHABET"]):
            pages = parse_pdf(f"data/raw/{ticker}_2025_10k.pdf")
            batch = create_chunks(
                [{**p, "text": clean_text(p["text"])} for p in pages],
                company=company,
                year=2025,
            )
            index_chunks(db, batch, embedding_model=m)
            chunks.extend(batch)
        for _, _, _, refs in cases:
            for ref in refs:
                if not any(c["page_number"] == ref[1] and hit(c, ref) for c in chunks):
                    raise ValueError(f"Reference missing from report: {ref}")
        bm = build_bm25_index(chunks)
        if args.answers:
            answers(db, m, r, bm, llm, output)
        else:
            retrieval(db, m, r, bm, output / "retrieval.csv")


if __name__ == "__main__":
    from groq import RateLimitError, APIConnectionError

    try:
        main()
    except (RateLimitError, APIConnectionError) as error:
        raise SystemExit(
            f"{type(error).__name__}: {error}. Completed work saved. Rerun with --answers to resume."
        )
