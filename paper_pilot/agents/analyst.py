"""AnalystAgent: RAG-based Q&A and cross-paper analysis."""

from __future__ import annotations

from agents import Agent, function_tool

from paper_pilot.prompts.templates import ANALYST_AGENT
from paper_pilot.tools.vector_store import get_or_create_collection, search_similar
from paper_pilot import config

_current_session_id: str = "default"


def set_session(session_id: str) -> None:
    global _current_session_id
    _current_session_id = session_id


@function_tool
def rag_search(query: str, n_results: int = 6, arxiv_id_filter: str = "") -> str:
    """Retrieve relevant passages from stored papers using semantic search.

    Args:
        query: The question or search phrase.
        n_results: Number of passages to retrieve (default 6).
        arxiv_id_filter: Optional arxiv ID to restrict search to a single paper.
    """
    collection = get_or_create_collection(_current_session_id)
    results = search_similar(
        collection,
        query,
        n_results=n_results,
        arxiv_id_filter=arxiv_id_filter if arxiv_id_filter else None,
    )

    if not results:
        return "No relevant passages found. The papers may not have been embedded yet."

    parts = []
    for i, r in enumerate(results, 1):
        parts.append(
            f"[{i}] (score={r['score']}) From: {r['title']} ({r['arxiv_id']})\n"
            f"{r['text'][:600]}\n"
        )
    return "\n---\n".join(parts)


def build_analyst_agent() -> Agent:
    return Agent(
        name="AnalystAgent",
        instructions=ANALYST_AGENT,
        tools=[rag_search],
        model=config.MAIN_MODEL,
    )
