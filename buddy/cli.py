"""Command-line interface.

    python main.py                     chat (ingests first if the index is empty)
    python main.py --ingest            re-upload notes, then chat
    python main.py --ask "QUESTION"    one question, then exit
    python main.py --subject calculus  only search notes for one subject
    python main.py --delete-index      delete the Pinecone index
"""

from __future__ import annotations

import argparse
import sys
import time

from buddy.config import EMBEDDING_OPTIONS, Settings, require_key
from buddy.retrieval import format_sources

HELP = "Commands: /sources (toggle)  /reset (new session)  /help  /quit"


def parse_args(argv=None) -> argparse.Namespace:
    d = Settings.from_env()
    p = argparse.ArgumentParser(description="Smart Study Buddy: RAG over your lecture notes")
    p.add_argument("--notes-dir", default=d.notes_dir)
    p.add_argument("--index", default=d.index_name, help="Pinecone index name")
    p.add_argument("--embeddings", choices=EMBEDDING_OPTIONS, default=d.embeddings)
    p.add_argument("--model", default=d.llm_model, help="OpenAI chat model")
    p.add_argument("--k", type=int, default=d.k, help="Chunks retrieved per question")
    p.add_argument("--chunk-size", type=int, default=d.chunk_size)
    p.add_argument("--chunk-overlap", type=int, default=d.chunk_overlap)
    p.add_argument("--max-pages", type=int, default=None, help="Ingest only the first N pages")
    p.add_argument("--subject", default=None, help="Restrict search to one subject")
    p.add_argument("--ingest", action="store_true", help="(Re)upload notes before chatting")
    p.add_argument("--ask", metavar="QUESTION", help="Ask one question and exit")
    p.add_argument("--no-sources", action="store_true", help="Hide retrieved sources")
    p.add_argument("--delete-index", action="store_true", help="Delete the index and exit")
    return p.parse_args(argv)


def settings_from_args(args: argparse.Namespace) -> Settings:
    base = Settings.from_env()
    base.notes_dir = args.notes_dir
    base.index_name = args.index
    base.embeddings = args.embeddings
    base.llm_model = args.model
    base.k = args.k
    base.chunk_size = args.chunk_size
    base.chunk_overlap = args.chunk_overlap
    return base


def build_buddy(settings: Settings, ingest: bool = False, max_pages=None, subject=None):
    """Wire up storage -> retriever -> StudyBuddy. Shared by the CLI and evaluation."""
    from buddy.ingest import ingest_notes
    from buddy.qa import StudyBuddy, build_llm
    from buddy.retrieval import NotesRetriever
    from buddy.vectorstore import get_vectorstore, vector_count

    require_key("OPENAI_API_KEY")
    store, index = get_vectorstore(settings)

    empty = vector_count(index) == 0
    if ingest or empty:
        if empty and not ingest:
            print("[..] Index is empty, ingesting notes first.")
        written = ingest_notes(
            store, settings.notes_dir, settings.chunk_size, settings.chunk_overlap, max_pages
        )
        if written:
            time.sleep(5)  # Pinecone stats are eventually consistent
    if vector_count(index) == 0:
        sys.exit("[error] No notes in the index. Add files to the notes folder and use --ingest.")

    retriever = NotesRetriever(store, k=settings.k)
    return StudyBuddy(retriever, build_llm(settings.llm_model), subject=subject)


def chat_loop(buddy, show_sources: bool = True) -> None:
    print(f"\nSmart Study Buddy ready. Ask about your notes.\n{HELP}\n")
    while True:
        try:
            q = input("You > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye! Happy studying.")
            return
        if not q:
            continue
        cmd = q.lower()
        if cmd in ("/quit", "/exit", "quit", "exit"):
            print("Bye! Happy studying.")
            return
        if cmd == "/reset":
            buddy.reset()
            print("[ok] Conversation cleared.\n")
            continue
        if cmd == "/sources":
            show_sources = not show_sources
            print(f"[ok] Sources {'on' if show_sources else 'off'}.\n")
            continue
        if cmd == "/help":
            print(HELP + "\n")
            continue
        try:
            answer = buddy.ask(q)
        except Exception as e:
            print(f"[error] {e}\n")
            continue
        print(f"\nBuddy > {answer.text}\n")
        if show_sources:
            print("Sources:\n" + format_sources(answer.sources) + "\n")


def main(argv=None) -> None:
    args = parse_args(argv)
    settings = settings_from_args(args)

    if args.delete_index:
        from buddy.vectorstore import delete_index

        ok = delete_index(settings)
        print(f"[ok] Deleted '{settings.index_name}'" if ok else f"[!] '{settings.index_name}' not found")
        return

    buddy = build_buddy(settings, ingest=args.ingest, max_pages=args.max_pages, subject=args.subject)

    if args.ask:
        answer = buddy.ask(args.ask)
        print(f"\n{answer.text}\n")
        if not args.no_sources:
            print("Sources:\n" + format_sources(answer.sources))
        return

    chat_loop(buddy, show_sources=not args.no_sources)
