"""
verification.py

A simple evidence-verification stage, per section 24 of the project spec:

    Retrieved Evidence
          |
    Answer Generation
          |
    Evidence Check
          |
      Supported?
       /       \\
     YES         NO
      |           |
    Answer     Retry / Refuse

This is deliberately a single yes/no check, not a retry-and-rewrite
loop -- looping the LLM until it produces something that passes is
exactly the kind of "overly autonomous agent" behavior section 2
warns against. If the check fails, we refuse once rather than
attempting to fix the answer automatically.
"""

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from src.generation.llm import load_llm

VERIFICATION_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You check whether an answer is fully supported by the given context. "
        "Reply with exactly one word: YES if every factual claim in the answer "
        "is directly supported by the context, or NO if the answer states "
        "anything -- a fact, number, or page reference -- that is not present "
        "in the context.",
    ),
    ("human", "Context:\n{context}\n\nAnswer to check:\n{answer}"),
])

# Shown to the user when the verification step fails -- distinct from
# rag_chain.NO_EVIDENCE_MESSAGE (which means "retrieval found nothing")
# vs. this (which means "retrieval found something, but the generated
# answer wasn't actually grounded in it").
UNSUPPORTED_ANSWER_MESSAGE = (
    "I found related information, but could not verify a fully supported "
    "answer from the available documents."
)


def is_answer_supported(answer: str, context: str, llm=None) -> bool:
    """
    Ask the LLM a single yes/no question: is `answer` fully supported
    by `context`?

    Args:
        answer: The generated answer text to check.
        context: The exact context that was given to the model that
            produced `answer` (rag_chain.format_context() output).
        llm: A pre-loaded LangChain chat model. If None, loads the
            default Groq model.

    Returns:
        True if the LLM judges the answer fully supported, False otherwise.
    """
    if llm is None:
        llm = load_llm()

    chain = VERIFICATION_PROMPT | llm | StrOutputParser()
    verdict = chain.invoke({"context": context, "answer": answer})
    return verdict.strip().upper().startswith("YES")
