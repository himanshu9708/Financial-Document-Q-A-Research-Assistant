"""
prompts.py

The grounded RAG prompt, per section 18 of the project spec.

This is deliberately a single, simple prompt (one system message +
one human message) rather than a chain of prompts — the goal of
Phase 5 is a basic, understandable LangChain RAG pipeline. Multi-step
prompting (query rewriting, self-critique, etc.) is exactly the kind
of "unnecessarily complicated chain" the spec asks us to avoid.

The rules below exist to keep answers grounded in the retrieved
evidence instead of the model's own training data:
    - only use the provided context
    - say so plainly when the context isn't enough
    - never invent facts, page numbers, or citations
    - calculate numbers carefully instead of guessing them
"""

from langchain_core.prompts import ChatPromptTemplate

SYSTEM_PROMPT = """You are a financial research assistant. You answer questions about \
company 10-K annual reports using ONLY the context provided below.

Rules you must follow:
- Use only the provided context. Do not use outside knowledge about these companies.
- If the context does not contain enough information to answer the question, say \
plainly that the information was not found in the available documents. Do not guess.
- Never invent facts, numbers, page numbers, or citations that are not present in \
the context.
- When answering numerical questions (revenue, growth, margins, etc.), use the \
numbers given in the context and calculate carefully. Show the calculation.
- Keep the answer focused and factual. Do not add commentary, opinions, or \
investment advice."""

HUMAN_TEMPLATE = "Context:\n{context}\n\nQuestion: {question}"

# LangChain's ChatPromptTemplate is what actually does the prompt
# templating here (section 16: LangChain must be the real
# orchestration, not just present in requirements.txt).
RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", HUMAN_TEMPLATE),
])
