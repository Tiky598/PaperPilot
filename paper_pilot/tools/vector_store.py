"""ChromaDB vector store wrapper with OpenAI embeddings."""

from __future__ import annotations

import chromadb
from chromadb.config import Settings
from openai import OpenAI
from typing import Optional

from paper_pilot import config


_client: Optional[chromadb.PersistentClient] = None
_openai: Optional[OpenAI] = None


def _get_chroma() -> chromadb.PersistentClient:
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(
            path=str(config.CHROMA_PATH),
            settings=Settings(anonymized_telemetry=False),
        )
    return _client


def _get_openai() -> OpenAI:
    global _openai
    if _openai is None:
        _openai = OpenAI(api_key=config.get_openai_api_key())
    return _openai


def _embed(texts: list[str]) -> list[list[float]]:
    """Embed a list of texts using OpenAI embedding API."""
    response = _get_openai().embeddings.create(
        model=config.EMBEDDING_MODEL,
        input=texts,
    )
    return [item.embedding for item in response.data]


def get_or_create_collection(session_id: str) -> chromadb.Collection:
    """Get or create a ChromaDB collection for a research session."""
    return _get_chroma().get_or_create_collection(
        name=f"session_{session_id}",
        metadata={"hnsw:space": "cosine"},
    )


def store_chunks(
    collection: chromadb.Collection,
    arxiv_id: str,
    chunks: list[dict],
    paper_title: str = "",
) -> int:
    """Embed and store paper chunks in the collection.

    Returns the number of chunks stored.
    """
    texts = [c["text"] for c in chunks]
    embeddings = _embed(texts)
    ids = [f"{arxiv_id}__chunk_{c['chunk_id']}" for c in chunks]
    metadatas = [
        {
            "arxiv_id": arxiv_id,
            "title": paper_title,
            "chunk_idx": c["chunk_id"],
        }
        for c in chunks
    ]
    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=texts,
        metadatas=metadatas,
    )
    return len(chunks)


def search_similar(
    collection: chromadb.Collection,
    query: str,
    n_results: int = 6,
    arxiv_id_filter: Optional[str] = None,
) -> list[dict]:
    """Search for similar chunks. Optionally filter by paper arxiv_id.

    Returns list of dicts: {text, arxiv_id, title, score}
    """
    query_embedding = _embed([query])[0]

    where = {"arxiv_id": arxiv_id_filter} if arxiv_id_filter else None

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    items = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        items.append(
            {
                "text": doc,
                "arxiv_id": meta.get("arxiv_id", ""),
                "title": meta.get("title", ""),
                "score": round(1 - dist, 4),  # cosine similarity
            }
        )
    return items


def delete_collection(session_id: str) -> None:
    """Delete a session's collection (cleanup)."""
    try:
        _get_chroma().delete_collection(f"session_{session_id}")
    except Exception:
        pass
