"""Configuration: one place for every tunable setting."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass

from dotenv import load_dotenv

# key -> (model name, vector dimension)
EMBEDDING_OPTIONS: dict[str, tuple[str, int]] = {
    "hf": ("sentence-transformers/all-MiniLM-L6-v2", 384),
    "openai": ("text-embedding-3-small", 1536),
}


@dataclass
class Settings:
    notes_dir: str = "./input_lecture_notes"
    index_name: str = "smart-study-buddy-notes"
    embeddings: str = "hf"
    llm_model: str = "gpt-4o-mini"
    cloud: str = "aws"
    region: str = "us-east-1"
    k: int = 3
    chunk_size: int = 1000
    chunk_overlap: int = 200

    @classmethod
    def from_env(cls) -> "Settings":
        """Build settings from .env / environment variables, falling back to defaults."""
        load_dotenv()
        d = cls()
        return cls(
            notes_dir=os.getenv("NOTES_DIR", d.notes_dir),
            index_name=os.getenv("PINECONE_INDEX", d.index_name),
            embeddings=os.getenv("EMBEDDINGS", d.embeddings),
            llm_model=os.getenv("LLM_MODEL", d.llm_model),
            cloud=os.getenv("PINECONE_CLOUD", d.cloud),
            region=os.getenv("PINECONE_REGION", d.region),
            k=int(os.getenv("RETRIEVAL_K", d.k)),
            chunk_size=int(os.getenv("CHUNK_SIZE", d.chunk_size)),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", d.chunk_overlap)),
        )

    @property
    def embedding_model(self) -> str:
        return EMBEDDING_OPTIONS[self.embeddings][0]

    @property
    def embedding_dim(self) -> int:
        return EMBEDDING_OPTIONS[self.embeddings][1]


def require_key(name: str) -> str:
    """Return an environment variable or exit with a helpful message."""
    value = os.getenv(name)
    if not value:
        sys.exit(f"[error] {name} is not set. Add it to your .env file or environment.")
    return value
