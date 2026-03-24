"""Configuration management for PaperPilot."""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


def get_openai_api_key() -> str:
    key = os.getenv("OPENAI_API_KEY", "")
    if not key:
        raise ValueError(
            "OPENAI_API_KEY not set. Copy .env.example to .env and fill in your API key."
        )
    return key


MAIN_MODEL: str = os.getenv("MAIN_MODEL", "gpt-4o")
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
MAX_PAPERS: int = int(os.getenv("MAX_PAPERS", "8"))
CHROMA_PATH: Path = Path(os.getenv("CHROMA_PATH", "./data/chroma"))
DOWNLOAD_DIR: Path = Path(os.getenv("DOWNLOAD_DIR", "./data/pdfs"))

# Ensure data directories exist at import time
CHROMA_PATH.mkdir(parents=True, exist_ok=True)
DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
