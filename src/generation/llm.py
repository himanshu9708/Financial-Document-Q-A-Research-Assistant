"""
llm.py

Loads the LangChain chat model used for answer generation, per
section 17 of the project spec: Groq is the primary (and, for now,
only) LLM provider, accessed through langchain-groq so LangChain
actually owns the model integration rather than us calling Groq's
API directly.

The API key is read from a local .env file (never hard-coded, never
committed — see .gitignore) via python-dotenv.
"""

import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq

# A capable, fast Groq-hosted model, good enough as a default for
# grounded QA over retrieved context. Not claimed to be the only or
# best choice — check https://console.groq.com/docs/models for the
# current model list, since Groq's available models change over time.
DEFAULT_MODEL_NAME = "openai/gpt-oss-20b"

# 0.0 = deterministic, "stick to the facts" behavior. Grounded
# financial Q&A should not benefit from creative sampling.
DEFAULT_TEMPERATURE = 0.0


def load_llm(
    model_name: str = DEFAULT_MODEL_NAME,
    temperature: float = DEFAULT_TEMPERATURE,
) -> ChatGroq:
    """
    Load a LangChain ChatGroq model.

    Args:
        model_name: Groq model to use, e.g. "llama-3.3-70b-versatile".
        temperature: Sampling temperature. 0.0 keeps answers
            deterministic and grounded.

    Returns:
        A LangChain ChatGroq chat model, ready to use in a chain
        (e.g. `prompt | llm | output_parser`).

    Raises:
        ValueError: If GROQ_API_KEY is not set in the environment /
            .env file.
    """
    load_dotenv()
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is not set. Copy .env.example to .env and add your "
            "key from https://console.groq.com/keys"
        )

    return ChatGroq(model=model_name, temperature=temperature, api_key=api_key)
