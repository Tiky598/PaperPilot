"""SearchAgent: finds papers on Arxiv."""

from __future__ import annotations

from agents import Agent, function_tool

from paper_pilot.prompts.templates import SEARCH_AGENT
from paper_pilot.tools.arxiv_client import search_papers, format_paper_list
from paper_pilot import config


@function_tool
def arxiv_search(query: str, max_results: int = 0) -> str:
    """Search Arxiv for academic papers.

    Args:
        query: The search query (can include authors, keywords, title fragments).
        max_results: Number of results to return. 0 means use the default from config.
    """
    n = max_results if max_results > 0 else config.MAX_PAPERS
    papers = search_papers(query, max_results=n)
    if not papers:
        return f"No papers found for query: '{query}'"

    # Store metadata in a simple format that other agents can reference
    result = format_paper_list(papers)
    # Append machine-readable IDs for the ReaderAgent
    id_list = ", ".join(
        f"{p.arxiv_id}|||{p.pdf_url}|||{p.title}" for p in papers
    )
    result += f"\n\n[PAPER_DATA]: {id_list}"
    return result


def build_search_agent() -> Agent:
    return Agent(
        name="SearchAgent",
        instructions=SEARCH_AGENT,
        tools=[arxiv_search],
        model=config.MAIN_MODEL,
    )
