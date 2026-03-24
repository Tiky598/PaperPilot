"""PDF download and text extraction using pymupdf4llm."""

from __future__ import annotations

import hashlib
import httpx
import pymupdf4llm
from pathlib import Path
from typing import Optional

from paper_pilot import config


def _pdf_path(arxiv_id: str) -> Path:
    """Return the local path for a downloaded PDF."""
    safe_id = arxiv_id.replace("/", "_").replace(":", "_")
    return config.DOWNLOAD_DIR / f"{safe_id}.pdf"


def download_pdf(pdf_url: str, arxiv_id: str) -> Path:
    """Download a PDF from the given URL, skip if already cached.

    Returns the local file path.
    """
    dest = _pdf_path(arxiv_id)
    if dest.exists():
        return dest

    with httpx.Client(follow_redirects=True, timeout=60) as client:
        resp = client.get(pdf_url)
        resp.raise_for_status()
        dest.write_bytes(resp.content)
    return dest


def parse_pdf_to_chunks(
    pdf_path: Path,
    chunk_size: int = 1000,
    overlap: int = 100,
) -> list[dict]:
    """Parse a PDF to text chunks.

    Returns a list of dicts with keys: 'text', 'chunk_id', 'page'.
    """
    md_text: str = pymupdf4llm.to_markdown(str(pdf_path))

    # Split into overlapping chunks
    chunks: list[dict] = []
    words = md_text.split()
    step = chunk_size - overlap

    for i, start in enumerate(range(0, len(words), step)):
        chunk_words = words[start : start + chunk_size]
        if not chunk_words:
            break
        text = " ".join(chunk_words)
        chunk_id = hashlib.md5(text.encode()).hexdigest()[:12]
        chunks.append(
            {
                "text": text,
                "chunk_id": f"{i:04d}_{chunk_id}",
                "char_offset": start,
            }
        )
    return chunks


def get_paper_full_text(pdf_path: Path) -> str:
    """Return full markdown text of a PDF (for summarization)."""
    return pymupdf4llm.to_markdown(str(pdf_path))
