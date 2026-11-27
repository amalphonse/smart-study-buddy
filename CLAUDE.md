# CLAUDE.md

Guidance for Claude Code when working in this repo.

## What this is

Smart Study Buddy: a conversational RAG assistant over the user's lecture notes (PDF/TXT/MD). Notes are chunked, embedded and stored in a Pinecone serverless index; questions are answered by `gpt-4o-mini` using only the retrieved chunks, with citations. This repo is **v1** (single RAG chain). **v2** (planned) adds a router that dispatches to Q&A, quiz and summarizer agents sharing one `search_notes` tool. See `README.md` for design rationale.

## Commands

```bash
source .venv/bin/activate
python main.py --ingest                      # upload notes to Pinecone (idempotent)
python main.py                               # interactive chat
python main.py --ask "question"              # one-shot
python main.py --subject <name>              # restrict search to a subject
python main.py --delete-index                # delete the Pinecone index (it bills while it exists)
python evaluate.py --out <name>.json         # score eval_questions.json
```

Keys live in `.env` (`OPENAI_API_KEY`, `PINECONE_API_KEY`), which is gitignored. Other settings are env vars read in `buddy/config.py` (`NOTES_DIR`, `RETRIEVAL_K`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `EMBEDDINGS`, `LLM_MODEL`, ...). There is no test suite; the evaluation harness is the check.

## Architecture

Layers, each depending only on those above it:

`config.py` → `vectorstore.py` → `ingest.py` → `retrieval.py` → `qa.py` → `cli.py` / `main.py`, plus `evaluation.py` / `evaluate.py`.

- **`NotesRetriever.search()` in `retrieval.py` is the only way anything reads the notes.** It returns plain `Passage` objects. Do not import Pinecone or call the vector store from `qa.py`, the CLI, or future agents. v2 wraps this one method as a tool.
- `StudyBuddy` in `qa.py` owns chat history as a list of `(question, answer)` tuples (not LangChain memory classes) so it can be inspected or handed to an orchestrator.
- Ingestion is a deterministic pipeline, not an agent. Chunk IDs are a SHA-1 of source, page, position and text, so re-ingesting unchanged notes overwrites rather than duplicates.

## Conventions and decisions to preserve

- **`temperature=0` stays.** It reduces drift from the notes and keeps evaluation runs comparable. Don't raise it to "improve" answers.
- **Grounded answers only.** The prompt in `qa.py` forbids outside knowledge and requires the exact `NOT_FOUND` message when context lacks the answer. `Answer.found` detects that message by string match, so changing the wording means updating `found` too.
- **Embedding dimension must match the index** (384 for `hf`, 1536 for `openai`). `connect_index` exits on mismatch; don't bypass it. Switching embeddings means a new index or `--delete-index`.
- Defaults (chunk 1000/200, k=3) are untuned on purpose; tune them through env vars and the eval, not by editing code.

## Evaluation rules

- **`baseline_v1.json` is the recorded v1 baseline. Never overwrite or regenerate it.** Write new runs to other filenames. `eval_results*.json` is gitignored for scratch runs.
- Scoring is keyword substring matching (case-insensitive, any keyword). Keep `expected_keywords` specific; generic words inflate scores.
- Change one thing at a time between runs and compare against the baseline. Report quality together with latency and cost.
- With about 16 answerable questions, one question is about 6 points; don't over-read small differences.

## Gotchas

- **Never commit `.env` or `data/`.** `data/` holds course material that isn't mine to redistribute.
- **Scanned PDFs yield no text.** The six `section-*.pdf` files in `data/` ingest as nearly empty. OCR is needed for them to be searchable.
- Some PDFs (the NLP cheat sheets) extract with spaces missing between words, which hurts retrieval. This caused one of the two baseline misses.
- `clean_text()` in `ingest.py` strips lone surrogate characters (emoji in slides) which otherwise crash chunk ID hashing with `UnicodeEncodeError`.
- On Intel Macs, torch tops out at 2.2.2, so `requirements.txt` pins `numpy<2`, `transformers<4.50` and `sentence-transformers<4`. Don't remove the pins without testing.
- Ingesting and evaluating call external services (Pinecone, OpenAI) and cost money; confirm before running them repeatedly.

## v2 notes

Router plus Q&A, quiz and summarizer agents, all using a `search_notes` tool built from `NotesRetriever.search()`. Priorities come from the v1 misses: re-ranking and hybrid search for ranking errors, better PDF extraction for the garbled-text error. Judge v2 by re-running the same eval against `baseline_v1.json`.
