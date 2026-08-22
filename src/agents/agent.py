"""
agent.py

The LangChain agent from sections 4 and 23 of the project spec, for
research-style questions that a single retrieve-then-answer pass
(rag_chain.answer_question) isn't built for -- comparisons across
companies, or questions that need a calculation on top of retrieved
numbers.

    User Question
          |
    LangChain Agent
          |
      Choose Tool
          |
     Execute Tool
          |
    Receive Result
          |
        Agent
          |
    Final Answer

We use LangChain's create_tool_calling_agent -- the model itself
decides which tool to call and with what input, using Groq's native
tool-calling support, rather than us hand-writing a decision tree of
"if the question contains X, call tool Y". That hand-written version
is exactly the kind of complicated agent logic section 2 warns
against; letting a tool-calling model pick from three clearly-
described tools (section 21) is the simpler approach here.

Per section 23, this agent is NOT meant to be used for every question
-- simple single-document lookups should go through
generation/rag_chain.answer_question() directly. The agent is for
questions the app decides need multiple tool calls (see app-layer
routing in Phase 8).
"""

from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from src.agents.tools import create_tools
from src.generation.llm import load_llm

AGENT_SYSTEM_PROMPT = """You are a financial research assistant. You answer \
questions about company 10-K annual reports using ONLY the tools available to \
you -- you have no other knowledge of these companies' finances.

Rules you must follow:
- Use search_documents for questions about a single company or topic.
- Use compare_documents whenever the question compares two or more companies, \
or asks about more than one company at once.
- Use calculator for any arithmetic (growth rates, differences, sums) instead \
of computing it yourself -- never do math in your head.
- Base your final answer only on what the tools return. Never invent facts, \
numbers, page numbers, or citations that a tool did not give you.
- If the tools do not return enough information to answer, say plainly that \
the information was not found in the available documents.
- Always mention which document(s) and page number(s) your answer is based on, \
exactly as returned by the tools."""


def build_agent_executor(
    tools: list,
    llm=None,
    verbose: bool = False
) -> AgentExecutor:

    if llm is None:
        llm = load_llm()

    prompt = ChatPromptTemplate.from_messages([
        ("system", AGENT_SYSTEM_PROMPT),
        ("human", "{input}"),
        MessagesPlaceholder("agent_scratchpad"),
    ])

    agent = create_tool_calling_agent(
        llm,
        tools,
        prompt
    )

    return AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=verbose,
        handle_parsing_errors=True,
        max_iterations=6,
        return_intermediate_steps=True,
    )


def run_agent(
    question: str,
    collection,
    bm25_index,
    llm=None,
    reranker=None,
    embedding_model=None,
    verbose: bool = False,
) -> dict:
    """
    Answer one research question end-to-end using the LangChain agent.

    Args:
        question: The user's natural-language research question.
        collection: A ChromaDB collection (see retrieval/vector_store.py).
        bm25_index: A BM25Index (see retrieval/bm25_retriever.py).
        llm: A pre-loaded LangChain chat model. If None, loads the default.
        reranker: A pre-loaded FlashRank Ranker, passed through to the tools.
        embedding_model: A pre-loaded SentenceTransformer, passed through
            to the tools.
        verbose: Passed through to build_agent_executor().

    Returns:
        {
            "answer": "...",                # the agent's final answer text
            "tool_calls": [                 # every tool call the agent made
                {"tool": "search_documents", "input": "...", "output": "..."},
                ...
            ],
        }
    """
    tools = create_tools(collection, bm25_index, reranker=reranker, embedding_model=embedding_model)
    executor = build_agent_executor(tools, llm=llm, verbose=verbose)

    result = executor.invoke({"input": question})

    tool_calls = [
        {"tool": action.tool, "input": action.tool_input, "output": observation}
        for action, observation in result.get("intermediate_steps", [])
    ]

    return {"answer": result["output"], "tool_calls": tool_calls}
