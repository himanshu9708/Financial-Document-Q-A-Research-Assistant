"""
tools.py

The three LangChain tools from section 21 of the project spec:

    search_documents    -> single-company / general lookups in the
                            financial knowledge base
    compare_documents   -> the same lookup run separately for two or
                            more companies, so their evidence can be
                            compared side by side
    calculator          -> reliable arithmetic (section 20), instead
                            of trusting the LLM to do math itself

create_tools() is a factory rather than three free functions because
each tool needs access to the ChromaDB collection and BM25 index to
actually search — bundling them via a closure keeps each tool's
LangChain-visible signature down to a single string argument, which
is what makes tool-calling reliable for the agent (Phase 6's
create_tool_calling_agent).
"""

from langchain_core.tools import tool

from src.generation.calculator import safe_calculate
from src.generation.rag_chain import NO_EVIDENCE_MESSAGE, format_context
from src.reranking.pipeline import DEFAULT_FINAL_TOP_K, retrieve_and_rerank

# Words that separate the two (or more) companies in a compare_documents
# input, tried in order. Kept as a short, explicit list rather than a
# clever regex, since the input always comes from an LLM writing plain
# English, not a strict machine format.
_COMPANY_SEPARATORS = [" vs ", " versus ", " and ", ","]


def _parse_compare_input(raw_input: str) -> tuple[list[str], str]:
    """
    Split a compare_documents input like "Apple vs Microsoft: revenue
    growth" into (["Apple", "Microsoft"], "revenue growth").

    Args:
        raw_input: The tool's raw input string.

    Returns:
        A (companies, topic) tuple. If no ":" is present, topic is ""
        and the whole input is treated as the companies part. If no
        recognized separator is found between companies, companies is
        a single-item list containing the whole companies part (the
        caller falls back to treating this like a normal search).
    """
    if ":" in raw_input:
        companies_part, topic = raw_input.split(":", 1)
    else:
        companies_part, topic = raw_input, ""

    companies_part = companies_part.strip()
    topic = topic.strip()

    for separator in _COMPANY_SEPARATORS:
        if separator in companies_part.lower():
            # Split on the separator case-insensitively but keep the
            # original casing of each company name.
            lowered = companies_part.lower()
            idx = lowered.index(separator)
            companies = [companies_part[:idx].strip(), companies_part[idx + len(separator):].strip()]
            return [c for c in companies if c], topic

    return [companies_part] if companies_part else [], topic


def create_tools(
    collection,
    bm25_index,
    reranker=None,
    embedding_model=None,
    top_k: int = DEFAULT_FINAL_TOP_K,
) -> list:
    """
    Build the LangChain tools, bound to a specific ChromaDB collection
    and BM25 index.

    Args:
        collection: A ChromaDB collection (see retrieval/vector_store.py).
        bm25_index: A BM25Index (see retrieval/bm25_retriever.py).
        reranker: A pre-loaded FlashRank Ranker, reused across every
            tool call. If None, each tool call loads the default.
        embedding_model: A pre-loaded SentenceTransformer, reused
            across every tool call. If None, each tool call loads the
            default.
        top_k: How many reranked chunks each search returns as evidence.

    Returns:
        A list of three LangChain tools: [search_documents,
        compare_documents, calculator], ready to pass to an agent.
    """

    @tool
    def search_documents(query: str) -> str:
        """Search the financial document knowledge base for information relevant
        to the query. Use this for questions about what is in the financial
        reports -- revenue, expenses, risk factors, management discussion, etc.
        Returns the most relevant excerpts, each labeled with its source
        document and page number."""
        chunks = retrieve_and_rerank(
            query, collection, bm25_index,
            embedding_model=embedding_model, reranker=reranker, final_top_k=top_k,
        )
        if not chunks:
            return NO_EVIDENCE_MESSAGE
        return format_context(chunks)

    @tool
    def compare_documents(input: str) -> str:
        """Compare information across two or more companies' financial reports.
        Input format: "<Company A> vs <Company B>: <topic>", for example
        "Apple vs Microsoft: revenue growth". Searches each company's reports
        separately for the topic and returns labeled excerpts for each company
        so they can be compared. Use this instead of search_documents whenever
        the question asks to compare, or asks about more than one company."""
        companies, topic = _parse_compare_input(input)

        if len(companies) < 2:
            # Not in the expected "A vs B: topic" shape -- fall back to
            # a normal search over the raw input rather than failing.
            chunks = retrieve_and_rerank(
                input, collection, bm25_index,
                embedding_model=embedding_model, reranker=reranker, final_top_k=top_k,
            )
            return format_context(chunks) if chunks else NO_EVIDENCE_MESSAGE

        sections = []
        for company in companies:
            company_query = f"{company} {topic}".strip()
            chunks = retrieve_and_rerank(
                company_query, collection, bm25_index,
                embedding_model=embedding_model, reranker=reranker, final_top_k=top_k,
            )
            body = format_context(chunks) if chunks else NO_EVIDENCE_MESSAGE
            sections.append(f"=== {company} ===\n{body}")

        return "\n\n".join(sections)

    @tool
    def calculator(expression: str) -> str:
        """Evaluate an arithmetic expression, e.g. "(120 - 100) / 100" to
        compute a growth rate, or "391.0 - 383.3" to find a difference. Use
        this for ANY math instead of calculating it yourself, so numbers are
        computed reliably. Only plain arithmetic (+ - * / ** and parentheses)
        is supported -- no variables."""
        try:
            result = safe_calculate(expression)
        except (ValueError, ZeroDivisionError) as error:
            return f"Could not calculate '{expression}': {error}"
        return str(result)

    return [search_documents, compare_documents, calculator]
