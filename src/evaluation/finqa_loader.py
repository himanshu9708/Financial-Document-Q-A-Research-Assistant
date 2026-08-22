"""
finqa_loader.py

Loads a sample of questions from FinQA for evaluation, per sections 7
and 25 of the project spec. FinQA is used ONLY to evaluate this
project's pipeline -- it is never added to the project's own
knowledge base (data/raw/), and answer_question() never retrieves
from it. See data/evaluation/FINQA_NOTES.md for the full explanation
of that separation.

Dataset source: "ibm-research/finqa" on the Hugging Face Hub, which
wraps the original FinQA release (Chen et al., EMNLP 2021,
https://github.com/czyssrs/FinQA) with a working `datasets` loading
script. Each row is one question about one company's earnings report,
with:
    pre_text / post_text  -> the report's text, as a list of sentences
    table                  -> the report's table, as a list of rows
    question               -> the question
    final_result            -> the gold numeric/text answer
    gold_inds               -> the exact sentences/table rows that
                                support the answer

Requires internet access on first call (downloads the dataset once,
then Hugging Face's local cache is reused).
"""

import random

import datasets

FINQA_DATASET_NAME = "ibm-research/finqa"


def _table_row_to_text(row: list[str]) -> str:
    """Render one table row as a single readable text chunk."""
    return " | ".join(str(cell) for cell in row)


def load_finqa_examples(split: str = "validation", n: int = 30, seed: int = 42) -> list[dict]:
    """
    Load a random sample of FinQA examples for evaluation.

    Args:
        split: Which FinQA split to sample from ("train", "validation",
            or "test"). "validation" is a reasonable default -- large
            enough to sample from, and not the split most commonly
            used to report FinQA's own published benchmark numbers.
        n: Number of examples to sample.
        seed: Random seed, so repeated runs sample the same examples
            (reproducible evaluation, not a new random subset every time).

    Returns:
        A list of up to n dicts:
            {
                "id": "ADI/2009/page_49.pdf-2",
                "question": "what was the percentage change in net revenue...",
                "answer": "14.1%",           # gold answer (final_result)
                "gold_facts": ["...", ...],  # exact supporting text spans
                "document_sentences": [...], # this example's own report,
                                              # as pre_text + table rows + post_text
            }

    Raises:
        RuntimeError: If the dataset can't be downloaded (e.g. no
            internet access).
    """
    try:
        dataset = datasets.load_dataset(
            FINQA_DATASET_NAME, 
            split=split,
            trust_remote_code=True,)
    except Exception as error:
        raise RuntimeError(
            f"Could not load the FinQA dataset ('{FINQA_DATASET_NAME}', split='{split}'). "
            f"This requires internet access on first run. Original error: {error}"
        ) from error

    indices = list(range(len(dataset)))
    random.Random(seed).shuffle(indices)
    selected_indices = indices[:n]

    examples = []
    for i in selected_indices:
        row = dataset[i]
        table_sentences = [_table_row_to_text(table_row) for table_row in row["table"]]
        document_sentences = list(row["pre_text"]) + table_sentences + list(row["post_text"])

        examples.append({
            "id": row["id"],
            "question": row["question"],
            "answer": row["final_result"],
            "gold_facts": list(row["gold_inds"]),
            "document_sentences": document_sentences,
        })

    return examples
