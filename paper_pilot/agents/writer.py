"""WriterAgent: generates structured research reports."""

from __future__ import annotations

from agents import Agent, function_tool

from paper_pilot.prompts.templates import WRITER_AGENT
from paper_pilot.tools.vector_store import get_or_create_collection, search_similar
from paper_pilot import config

_current_session_id: str = "default"


def set_session(session_id: str) -> None:
    global _current_session_id
    _current_session_id = session_id


@function_tool
def rag_search(query: str, n_results: int = 8) -> str:
    """Retrieve relevant passages from stored papers for report writing.

    Args:
        query: The question or topic to search for.
        n_results: Number of passages to retrieve.
    """
    collection = get_or_create_collection(_current_session_id)
    results = search_similar(collection, query, n_results=n_results)

    if not results:
        return "No relevant passages found."

    parts = []
    for i, r in enumerate(results, 1):
        parts.append(
            f"[{i}] From '{r['title']}' ({r['arxiv_id']}, score={r['score']}):\n"
            f"{r['text'][:500]}\n"
        )
    return "\n---\n".join(parts)


def build_writer_agent() -> Agent:
    return Agent(
        name="WriterAgent",
        instructions=WRITER_AGENT,
        tools=[rag_search],
        model=config.MAIN_MODEL,
    )
