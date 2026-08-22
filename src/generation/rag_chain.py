"""
rag_chain.py

The actual LangChain RAG pipeline, per section 16 of the project spec:

    Question
       |
    Retriever   <- retrieve_and_rerank() from Phase 3+4
       |
    Reranker
       |
    Relevant Context
       |
    LangChain Prompt   <- prompts.RAG_PROMPT
       |
    Groq Chat Model     <- llm.load_llm()
       |
    Answer

We deliberately do NOT hide the retrieval logic behind this chain.
answer_question() returns the retrieved chunks and the exact context
string sent to the LLM alongside the answer, so it's always possible
to see:
    - where the chunks came from (retrieved_chunks: document_name,
      page_number, chunk_id)
    - how they were ranked (each chunk's hybrid_score / rerank_score)
    - what context was actually sent to the LLM (context_sent_to_llm)

Citations (section 19) are built from the retrieved chunks themselves,
not from anything the LLM writes, so a page number can never be
invented by the model — it's always transcribed straight from
whichever chunk it was pulled from.
"""

from langchain_core.output_parsers import StrOutputParser

from src.generation.llm import load_llm
from src.generation.prompts import RAG_PROMPT
from src.generation.verification import UNSUPPORTED_ANSWER_MESSAGE, is_answer_supported
from src.reranking.pipeline import DEFAULT_CANDIDATE_POOL_SIZE, DEFAULT_FINAL_TOP_K, retrieve_and_rerank

# Required verbatim by section 19 of the spec when retrieval finds
# nothing usable — the system must say this instead of guessing.
NO_EVIDENCE_MESSAGE = "I could not find sufficient evidence in the available documents."


def format_context(chunks: list[dict]) -> str:
    """
    Format retrieved chunks into the numbered context block sent to
    the LLM, each one labeled with its source so citations can be
    built directly from this same list afterward.

    Args:
        chunks: Reranked chunks from retrieve_and_rerank(), each with
            at least "document_name", "page_number", "text".

    Returns:
        A single string like:
            [Source 1: aapl_2024_10k.pdf, page 31]
            Apple's total net sales increased to $391.0 billion...

            [Source 2: aapl_2024_10k.pdf, page 34]
            ...
    """
    blocks = []
    for i, chunk in enumerate(chunks, start=1):
        header = f"[Source {i}: {chunk['document_name']}, page {chunk['page_number']}]"
        blocks.append(f"{header}\n{chunk['text']}")
    return "\n\n".join(blocks)


def format_sources(chunks: list[dict]) -> list[dict]:
    """
    Build the deduplicated, human-readable source list for an answer,
    per section 19's citation format.

    Multiple chunks from the same document+page collapse into one
    source entry — the user doesn't need to see "page 31" listed
    three times because three chunks from that page were retrieved.

    Args:
        chunks: Reranked chunks from retrieve_and_rerank().

    Returns:
        A list of unique {"document_name": ..., "page_number": ...}
        dicts, sorted by document name then page number.
    """
    unique = {(c["document_name"], c["page_number"]) for c in chunks}
    sorted_sources = sorted(unique, key=lambda pair: (pair[0], pair[1]))
    return [{"document_name": name, "page_number": page} for name, page in sorted_sources]


def build_rag_chain(llm=None):
    """
    Build the LangChain RAG chain: prompt -> LLM -> plain-text output.

    Args:
        llm: A pre-loaded LangChain chat model. If None, loads the
            default Groq model via llm.load_llm().

    Returns:
        A LangChain Runnable. Call `.invoke({"context": ..., "question": ...})`
        to get back a plain answer string.
    """
    if llm is None:
        llm = load_llm()
    return RAG_PROMPT | llm | StrOutputParser()


def answer_question(
    query: str,
    collection,
    bm25_index,
    llm=None,
    reranker=None,
    embedding_model=None,
    candidate_pool_size: int = DEFAULT_CANDIDATE_POOL_SIZE,
    final_top_k: int = DEFAULT_FINAL_TOP_K,
    verify_evidence: bool = True,
    companies: list[str] | None = None,
) -> dict:
    """
    Answer one question end-to-end: retrieve + rerank evidence,
    generate a grounded answer with citations, then (per section 24)
    verify the answer is actually supported by that evidence before
    returning it.

    If retrieval finds nothing, this returns NO_EVIDENCE_MESSAGE
    without calling the LLM at all — there's no context that could
    produce a grounded answer, so there's nothing useful for the LLM
    to do (and it saves an API call).

    Args:
        query: The user's natural-language question.
        collection: A ChromaDB collection (see retrieval/vector_store.py).
        bm25_index: A BM25Index (see retrieval/bm25_retriever.py).
        llm: A pre-loaded LangChain chat model. If None, loads the
            default Groq model once and reuses it for both answer
            generation and evidence verification.
        reranker: A pre-loaded FlashRank Ranker, passed through to
            retrieve_and_rerank(). If None, loads the default.
        embedding_model: A pre-loaded SentenceTransformer, passed
            through to retrieve_and_rerank(). If None, loads the default.
        candidate_pool_size: Passed through to retrieve_and_rerank().
        final_top_k: Passed through to retrieve_and_rerank() — how
            many chunks become the evidence for this answer.
        verify_evidence: If True (default), runs the evidence-check
            stage and replaces the answer with UNSUPPORTED_ANSWER_MESSAGE
            if the LLM judges it isn't fully grounded in the retrieved
            context. Set False to skip the extra verification call
            (e.g. for faster iteration during development).
        companies: If given, only search chunks from these companies —
            passed through to retrieve_and_rerank(). None searches
            every indexed company.

    Returns:
        {
            "answer": "...",                  # the LLM's grounded answer text
            "sources": [                      # see format_sources()
                {"document_name": "...", "page_number": 31},
                ...
            ],
            "retrieved_chunks": [...],        # full reranked chunks, for debugging
            "context_sent_to_llm": "...",     # exact string sent to the LLM
            "evidence_supported": True,       # False if the verification
                                               # step rejected the answer
        }
    """
    chunks = retrieve_and_rerank(
        query,
        collection,
        bm25_index,
        embedding_model=embedding_model,
        reranker=reranker,
        candidate_pool_size=candidate_pool_size,
        final_top_k=final_top_k,
        companies=companies,
    )

    if not chunks:
        return {
            "answer": NO_EVIDENCE_MESSAGE,
            "sources": [],
            "retrieved_chunks": [],
            "context_sent_to_llm": "",
            "evidence_supported": False,
        }

    if llm is None:
        llm = load_llm()

    context = format_context(chunks)
    chain = build_rag_chain(llm)
    answer_text = chain.invoke({"context": context, "question": query})

    if verify_evidence and not is_answer_supported(answer_text, context, llm=llm):
        return {
            "answer": UNSUPPORTED_ANSWER_MESSAGE,
            "sources": [],
            "retrieved_chunks": chunks,
            "context_sent_to_llm": context,
            "evidence_supported": False,
        }

    return {
        "answer": answer_text,
        "sources": format_sources(chunks),
        "retrieved_chunks": chunks,
        "context_sent_to_llm": context,
        "evidence_supported": True,
    }


def format_answer_display(result: dict) -> str:
    """
    Render an answer_question() result as the plain-text layout shown
    in section 19 of the spec, for printing in a terminal/notebook
    (Streamlit gets its own layout in Phase 8).

    Args:
        result: The dict returned by answer_question().

    Returns:
        A formatted string:
            Answer
            ----------------

            <answer text>

            Sources
            ----------------

            1. <document_name> — Page <page_number>
            ...
        If there are no sources, the "Sources" section is omitted.
    """
    lines = ["Answer", "-" * 16, "", result["answer"]]

    if result["sources"]:
        lines += ["", "Sources", "-" * 16, ""]
        for i, source in enumerate(result["sources"], start=1):
            lines.append(f"{i}. {source['document_name']} — Page {source['page_number']}")

    return "\n".join(lines)
