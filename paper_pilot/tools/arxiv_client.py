"""Arxiv paper search client."""

from __future__ import annotations

import arxiv
from dataclasses import dataclass
from typing import Optional

from paper_pilot import config


@dataclass
class PaperMeta:
    """Metadata for a single paper."""
    arxiv_id: str
    title: str
    authors: list[str]
    abstract: str
    pdf_url: str
    published: str
    categories: list[str]

    def short_id(self) -> str:
        """Return the short arxiv id (e.g. '2401.00001')."""
        return self.arxiv_id.split("/")[-1]

    def to_dict(self) -> dict:
        return {
            "arxiv_id": self.arxiv_id,
            "title": self.title,
            "authors": self.authors,
            "abstract": self.abstract,
            "pdf_url": self.pdf_url,
            "published": self.published,
            "categories": self.categories,
        }

    def summary(self) -> str:
        """Human-readable one-paragraph summary for use in prompts."""
        authors_str = ", ".join(self.authors[:3])
        if len(self.authors) > 3:
            authors_str += " et al."
        return (
            f"**{self.title}**\n"
            f"Authors: {authors_str} ({self.published[:4]})\n"
            f"ID: {self.arxiv_id}\n"
            f"Abstract: {self.abstract[:500]}..."
        )


def search_papers(
    query: str,
    max_results: Optional[int] = None,
    sort_by: str = "relevance",
) -> list[PaperMeta]:
    """Search Arxiv and return a list of PaperMeta objects.

    Args:
        query: Search query string.
        max_results: Maximum number of results (defaults to config.MAX_PAPERS).
        sort_by: "relevance" or "lastUpdatedDate" or "submittedDate".
    """
    n = max_results or config.MAX_PAPERS

    sort_map = {
        "relevance": arxiv.SortCriterion.Relevance,
        "lastUpdatedDate": arxiv.SortCriterion.LastUpdatedDate,
        "submittedDate": arxiv.SortCriterion.SubmittedDate,
    }
    criterion = sort_map.get(sort_by, arxiv.SortCriterion.Relevance)

    client = arxiv.Client()
    search = arxiv.Search(
        query=query,
        max_results=n,
        sort_by=criterion,
    )

    papers: list[PaperMeta] = []
    for result in client.results(search):
        papers.append(
            PaperMeta(
                arxiv_id=result.entry_id,
                title=result.title,
                authors=[str(a) for a in result.authors],
                abstract=result.summary,
                pdf_url=result.pdf_url,
                published=str(result.published.date()),
                categories=result.categories,
            )
        )
    return papers


def format_paper_list(papers: list[PaperMeta]) -> str:
    """Format a list of papers into a readable string for prompts."""
    lines = [f"Found {len(papers)} papers:\n"]
    for i, p in enumerate(papers, 1):
        authors_str = ", ".join(p.authors[:2])
        if len(p.authors) > 2:
            authors_str += " et al."
        lines.append(
            f"{i}. [{p.arxiv_id}] {p.title}\n"
            f"   {authors_str} ({p.published[:4]})\n"
            f"   {p.abstract[:200]}...\n"
        )
    return "\n".join(lines)
