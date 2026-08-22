"""
ragas_eval.py

RAG evaluation using RAGAS, per section 26 of the project spec:
faithfulness, answer relevance, context precision, and answer
correctness -- run against this project's own answer_question()
outputs, never against fabricated or hand-picked examples.

RAGAS needs an LLM and an embedding model of its own to compute these
metrics (e.g. faithfulness works by asking an LLM to check each claim
in the answer against the retrieved context). We reuse the project's
own Groq LLM (generation/llm.py) as that judge, and a LangChain-
wrapped version of the same sentence-transformers model used
everywhere else for retrieval (embeddings/embedder.py), rather than
letting RAGAS fall back to its own default (OpenAI), which this
project doesn't use or hold a key for.
"""

from datasets import Dataset
from langchain_community.embeddings import HuggingFaceEmbeddings
from ragas import evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import answer_correctness, answer_relevancy, context_precision, faithfulness

from src.embeddings.embedder import DEFAULT_MODEL_NAME as DEFAULT_EMBEDDING_MODEL_NAME
from src.generation.llm import load_llm
from src.generation.rag_chain import answer_question

DEFAULT_METRICS = [faithfulness, answer_relevancy, context_precision, answer_correctness]


def build_ragas_dataset(
    examples: list[dict],
    collection,
    bm25_index,
    llm=None,
    reranker=None,
    embedding_model=None,
) -> Dataset:
    """
    Run the real RAG pipeline (answer_question) over a set of
    evaluation questions and package the results into the shape RAGAS
    expects.

    Args:
        examples: A list of {"question": "...", "answer": "..."} dicts
            -- "answer" here is the gold/reference answer, i.e. RAGAS's
            "ground_truth". finqa_loader.load_finqa_examples() output
            works directly (it has both keys).
        collection: A ChromaDB collection (see retrieval/vector_store.py).
        bm25_index: A BM25Index (see retrieval/bm25_retriever.py).
        llm, reranker, embedding_model: Passed straight through to
            answer_question().

    Returns:
        A HuggingFace Dataset with one row per example (columns:
        question, contexts, answer, ground_truth), skipping any
        example where retrieval found no evidence at all -- there's
        nothing meaningful for RAGAS to score in that case.
    """
    rows = []
    for example in examples:
        result = answer_question(
            example["question"], collection, bm25_index,
            llm=llm, reranker=reranker, embedding_model=embedding_model,
            # Score the raw generation, not the post-verification
            # refusal message -- we want RAGAS's own, independent
            # judgment of faithfulness/correctness, not a pipeline
            # that already filtered out ungrounded answers.
            verify_evidence=False,
        )
        if not result["retrieved_chunks"]:
            continue

        rows.append({
            "question": example["question"],
            "contexts": [chunk["text"] for chunk in result["retrieved_chunks"]],
            "answer": result["answer"],
            "ground_truth": example["answer"],
        })

    return Dataset.from_list(rows)


def run_ragas_evaluation(
    dataset: Dataset,
    llm=None,
    embedding_model_name: str = DEFAULT_EMBEDDING_MODEL_NAME,
    metrics: list = None,
):
    """
    Score a RAGAS dataset.

    Args:
        dataset: A Dataset from build_ragas_dataset().
        llm: A pre-loaded LangChain chat model to use as RAGAS's judge.
            If None, loads the default Groq model.
        embedding_model_name: Sentence-transformers model name for
            RAGAS's embedding-based metrics (e.g. context_precision).
            Defaults to the same model the rest of the project uses,
            so evaluation isn't scored against a different semantic
            space than retrieval actually uses.
        metrics: Which RAGAS metrics to compute. Defaults to
            DEFAULT_METRICS (faithfulness, answer_relevancy,
            context_precision, answer_correctness).

    Returns:
        RAGAS's EvaluationResult. Call `.to_pandas()` on it for a
        per-row + aggregate score table.
    """
    if not len(dataset):
        raise ValueError(
            "run_ragas_evaluation() received an empty dataset -- nothing to score. "
            "Check that build_ragas_dataset() found retrievable evidence for at least one example."
        )

    if llm is None:
        llm = load_llm()
    if metrics is None:
        metrics = DEFAULT_METRICS

    ragas_llm = LangchainLLMWrapper(llm)
    ragas_embeddings = LangchainEmbeddingsWrapper(HuggingFaceEmbeddings(model_name=embedding_model_name))

    return evaluate(dataset, metrics=metrics, llm=ragas_llm, embeddings=ragas_embeddings)
