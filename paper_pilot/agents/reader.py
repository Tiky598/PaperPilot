"""ReaderAgent: downloads, parses, and embeds papers."""

from __future__ import annotations

from agents import Agent, function_tool

from paper_pilot.prompts.templates import READER_AGENT
from paper_pilot.tools.pdf_parser import download_pdf, parse_pdf_to_chunks
from paper_pilot.tools.vector_store import get_or_create_collection, store_chunks
from paper_pilot import config

# Session state shared across tool calls within one run
_current_session_id: str = "default"


def set_session(session_id: str) -> None:
    global _current_session_id
    _current_session_id = session_id


@function_tool
def download_and_embed_paper(arxiv_id: str, pdf_url: str, title: str = "") -> str:
    """Download a paper PDF, parse it, and store embeddings in the vector database.

    Args:
        arxiv_id: The arxiv ID of the paper (e.g. 'http://arxiv.org/abs/2401.00001v1').
        pdf_url: Direct URL to the PDF file.
        title: Title of the paper (used as metadata).
    """
    try:
        # Download
        pdf_path = download_pdf(pdf_url, arxiv_id)

        # Parse to chunks
        chunks = parse_pdf_to_chunks(pdf_path)
        if not chunks:
            return f"WARNING: Could not extract text from {title or arxiv_id}"

        # Store in vector DB
        collection = get_or_create_collection(_current_session_id)
        n_stored = store_chunks(collection, arxiv_id, chunks, paper_title=title)

        return (
            f"OK: '{title}' — downloaded, parsed into {len(chunks)} chunks, "
            f"embedded and stored ({n_stored} vectors)."
        )
    except Exception as e:
        return f"ERROR processing '{title or arxiv_id}': {e}"


def build_reader_agent() -> Agent:
    return Agent(
        name="ReaderAgent",
        instructions=READER_AGENT,
        tools=[download_and_embed_paper],
        model=config.MAIN_MODEL,
    )
