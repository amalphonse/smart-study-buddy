"""Retrieval: the single entry point to your notes.

Everything that reads from the vector store goes through NotesRetriever.search().
In v2, wrap that one method as a tool (e.g. `search_notes`) and give it to any
agent: Q&A, quiz generator, summarizer. No agent needs to know about Pinecone.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever


@dataclass
class Passage:
    """A retrieved chunk of notes, independent of any LangChain/Pinecone types."""

    text: str
    source: str = "unknown"
    page: int | None = None
    subject: str | None = None
    score: float | None = None

    @classmethod
    def from_document(cls, doc: Document, score: float | None = None) -> "Passage":
        m = doc.metadata or {}
        page = m.get("page")
        return cls(
            text=doc.page_content,
            source=m.get("source", "unknown"),
            page=int(page) if isinstance(page, (int, float)) else None,
            subject=m.get("subject"),
            score=score,
        )

    @property
    def location(self) -> str:
        return f"{self.source}, p.{self.page + 1}" if self.page is not None else self.source


class NotesRetriever:
    def __init__(self, vectorstore, k: int = 3):
        self.vectorstore = vectorstore
        self.k = k

    @staticmethod
    def _filter(subject: str | None) -> dict | None:
        # Pinecone metadata filter syntax.
        return {"subject": {"$eq": subject}} if subject else None

    def search(self, query: str, k: int | None = None, subject: str | None = None) -> list[Passage]:
        """Return the k most relevant passages for a query, optionally limited to one subject."""
        kwargs = {"k": k or self.k}
        if subject:
            kwargs["filter"] = self._filter(subject)
        results = self.vectorstore.similarity_search_with_score(query, **kwargs)
        return [Passage.from_document(doc, score) for doc, score in results]

    def as_langchain_retriever(self, subject: str | None = None) -> BaseRetriever:
        """Adapter for LangChain chains that expect a BaseRetriever."""
        search_kwargs: dict = {"k": self.k}
        if subject:
            search_kwargs["filter"] = self._filter(subject)
        return self.vectorstore.as_retriever(search_type="similarity", search_kwargs=search_kwargs)


def format_passages_for_prompt(passages: list[Passage]) -> str:
    """Render passages as context for an LLM, with citations it can repeat."""
    if not passages:
        return "(no relevant notes found)"
    return "\n\n".join(f"[{i}] ({p.location})\n{p.text}" for i, p in enumerate(passages, 1))


def format_sources(passages: list[Passage], preview_chars: int = 140) -> str:
    """Short human-readable source list for the CLI."""
    if not passages:
        return "  (no sources retrieved)"
    lines = []
    for i, p in enumerate(passages, 1):
        preview = " ".join(p.text.split())[:preview_chars]
        lines.append(f"  {i}. [{p.location}] {preview}...")
    return "\n".join(lines)
