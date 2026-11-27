# Smart Study Buddy: RAG for Your Lecture Notes

A conversational study assistant that answers questions **only from your own lecture notes**, cites the file and page it used, and says "I couldn't find that in your notes" instead of guessing.

> **Status: Version 1 (complete, evaluated).** This repo is the baseline: a single, well-tested RAG chain with a measured evaluation score. **Version 2 is planned** and adds a router/orchestrator that sends each request to a specialist agent (Q&A, quiz, summarizer). See the [Roadmap](#roadmap-version-2-router--specialist-agents). I built v1 first and measured it so v2's improvements can be proven with numbers rather than claimed.

## At a glance

| | |
|---|---|
| **What it does** | Ingests PDFs, text and Markdown notes, then answers questions grounded in them, with citations |
| **Stack** | Python, LangChain, Pinecone (serverless), Sentence Transformers, OpenAI `gpt-4o-mini` |
| **Baseline results (v1)** | Retrieval hit rate **93.8%**, answer hit rate **87.5%**, correct refusal rate **100%**, about **1.8 s** per answer (20-question set) |
| **Engineering focus** | Modular layers, deterministic ingestion, an evaluation harness built *before* adding features |
| **Next** | v2: router plus Q&A, quiz and summarizer agents sharing one retrieval tool |

## The problem

Students collect notes across many subjects and need to find specific facts fast. General chatbots answer from the open internet, which can be wrong or off-syllabus. This project answers from the student's own material, and shows its sources so every answer can be checked.

## How it works

1. **Ingest.** Load `.txt`, `.md` and `.pdf` notes, clean extraction artifacts, and tag each page with its source file, page number and subject.
2. **Chunk and embed.** Split into overlapping chunks and convert each to a vector with a sentence-embedding model.
3. **Store.** Upsert vectors into a [Pinecone](https://www.pinecone.io/) serverless index.
4. **Ask.** A follow-up question is first rewritten into a standalone query using the chat history. The top 3 most similar chunks are retrieved, and the LLM answers using only those chunks.
5. **Cite or refuse.** The answer lists the file and page of each source. If the notes don't contain the answer, it replies with a fixed "not in your notes" message.

## Architecture

Two flows share one Pinecone index: an **ingestion pipeline** you run when your notes change, and a **question-answering loop** you use while studying.

```mermaid
flowchart LR
    subgraph ING["1 · Ingestion pipeline (python main.py --ingest)"]
        direction TB
        F["Lecture notes<br/>.pdf · .txt · .md"] --> L["Load & clean<br/>PyPDFLoader / TextLoader<br/>fix PDF glyph artifacts"]
        L --> T["Tag metadata<br/>source · page · subject"]
        T --> C["Chunk<br/>RecursiveCharacterTextSplitter<br/>1000 chars, 200 overlap"]
        C --> E1["Embed<br/>all-MiniLM-L6-v2 (384-d)<br/>or text-embedding-3-small (1536-d)"]
    end

    DB[("Pinecone<br/>serverless index<br/>cosine similarity")]
    E1 -- "upsert vectors<br/>(deterministic IDs)" --> DB

    subgraph QA["2 · Question answering (python main.py)"]
        direction TB
        U["Student question"] --> R["Condense<br/>question + chat history<br/>→ standalone query"]
        R --> E2["Embed query"]
        P["Build prompt<br/>top-k chunks + question<br/>+ answer-only-from-notes rules"] --> G["LLM<br/>gpt-4o-mini, temperature 0"]
        G --> A["Answer + cited sources<br/>or 'not in your notes'"]
        A --> H["Chat history<br/>(session memory)"]
    end

    E2 -- "similarity search<br/>(optional subject filter)" --> DB
    DB -- "top-k chunks" --> P
    H -. "next follow-up" .-> R
```

### Components

| Layer | Module | Responsibility |
|---|---|---|
| Configuration | `buddy/config.py` | All settings (models, index, chunking, `k`) from `.env` with sensible defaults |
| Storage | `buddy/vectorstore.py` | Embedding model and Pinecone index: create, connect, check dimensions, delete |
| Ingestion | `buddy/ingest.py` | Load → clean → tag → chunk → upsert. Deterministic IDs mean re-ingesting unchanged notes overwrites instead of duplicating |
| Retrieval | `buddy/retrieval.py` | `NotesRetriever.search(query, k, subject)` is the only way the rest of the app reads your notes. Returns plain `Passage` objects, with no Pinecone or LangChain types leaking out |
| Reasoning | `buddy/qa.py` | `StudyBuddy`: condenses follow-ups, retrieves, prompts the LLM, keeps chat history |
| Interface | `buddy/cli.py`, `main.py` | Interactive chat, one-shot questions, index management |
| Evaluation | `buddy/evaluation.py`, `evaluate.py` | Scores retrieval, answers and refusals against a question set |

Each layer depends only on the layers above it in this table, so the vector database, embedding model, LLM or interface can each be swapped without touching the rest.

## Design decisions and why

### Why temperature 0

The model is a **reader**, not a writer. Its job is to restate what the retrieved notes say, so there is nothing to gain from creativity and a lot to lose: higher temperatures make the model more likely to drift from the source text and invent plausible-sounding details, which is the worst failure for a study tool.

Temperature 0 also makes the system **reproducible**. The same question and the same notes give (near-)identical answers, so when I change one thing in v2 (say, add re-ranking) any change in the evaluation score comes from that change, not from sampling noise. A baseline you can't reproduce isn't a baseline.

### Why Pinecone

- **Managed and serverless.** No database to host, patch or size. I can create an index from code in seconds and delete it when I'm done, which suits a project where the corpus is small and usage is bursty.
- **Metadata filtering built in.** Every chunk carries a `subject` field, so a search can be restricted to one course (`--subject calculus`) in the same query, with no separate filtering step.
- **It's what production RAG systems use.** Using a hosted vector database, with API keys, index lifecycle, dimension checks and cost handling, is closer to real work than an in-memory store.
- **A clear upgrade path.** Pinecone supports sparse-dense (hybrid) vectors and hosted re-ranking, both of which are v2 candidates.

**Trade-offs I accepted:** it needs an account and network access, and it costs money if left running (`--delete-index` exists for this reason). For a purely local, offline tool, FAISS or Chroma would be simpler. Because all access goes through `NotesRetriever`, switching stores means changing one module.

### Why this chunking strategy (1000 characters, 200 overlap)

- **Recursive splitting.** `RecursiveCharacterTextSplitter` tries to break on paragraph boundaries first, then lines, then sentences, then words, so chunks tend to hold a complete idea rather than cutting mid-sentence.
- **1000 characters (about 150 to 250 tokens).** Big enough to carry a full explanation or a short worked example, small enough that the 3 retrieved chunks stay focused and cheap to send to the LLM. It also fits the embedding model, `all-MiniLM-L6-v2`, which reads up to about 256 tokens per input and truncates beyond that.
- **200-character overlap (20%).** An answer that straddles a chunk boundary still appears whole in at least one chunk.
- **Page-level metadata survives chunking**, which is what makes page-accurate citations possible.

**Honest caveat:** these are sensible defaults, not tuned values. The evaluation harness exists so that they can be tuned. `CHUNK_SIZE`, `CHUNK_OVERLAP` and `RETRIEVAL_K` are environment variables, and each experiment is one command.

### Other choices

- **Grounded answers only.** The prompt forbids outside knowledge and requires an exact "couldn't find it in your notes" reply when the context doesn't contain the answer. The evaluation confirms the refusals work (4 of 4).
- **Free local embeddings by default.** `all-MiniLM-L6-v2` runs on the user's machine at no cost. OpenAI embeddings are available with `--embeddings openai`, but need their own index because the vector size differs (384 vs 1536). The app checks this and exits with a clear message instead of corrupting the index.
- **Ingestion is a pipeline, not an agent.** Loading and embedding involve no decisions, so they are plain, repeatable code. Agents are reserved for the parts of v2 that need judgment (routing and tool use).
- **Chat history is owned by the app**, not hidden inside a framework memory class, so it can be inspected and passed to an orchestrator in v2.

## Evaluation: the v1 baseline

I built the evaluation harness before adding features, so v2 can be compared against real numbers. The question set (`eval_questions.json`) has 20 questions written from my own notes: 16 answerable and 4 unanswerable. Results are in `baseline_v1.json`, together with the exact settings used (`k=3`, MiniLM embeddings, 1000/200 chunking, `gpt-4o-mini`).

| Metric | What it measures | v1 result |
|---|---|---|
| `retrieval_hit_rate` | Answerable questions where an expected keyword appeared in the retrieved chunks | **0.938** (15/16) |
| `answer_hit_rate` | Answerable questions where an expected keyword appeared in the answer | **0.875** (14/16) |
| `refusal_rate` | Unanswerable questions correctly refused | **1.0** (4/4) |
| `avg_seconds` | Mean time per answer | **1.78 s** |

### What the failures taught me

Both misses are real retrieval failures, and the system handled them safely by refusing rather than guessing:

1. **Bi-encoder vs cross-encoder:** the answer is in my RAG notes, but similar-sounding Transformer "encoder/decoder" chunks outranked it. That is a **ranking** problem, and the kind of thing re-ranking is designed to fix.
2. **Positional encoding:** the source PDF's text extracts with the spaces missing between words, which the embedding model reads poorly. That is an **ingestion-quality** problem, fixable by better PDF text extraction or OCR.

These two failures set the priorities for v2.

### Limitations of this evaluation

- With 16 answerable questions, one question moves a score by about 6 points, so small differences are noise.
- Scoring uses keyword matching. It is cheap and repeatable, but it can't judge whether an answer is *correct*, only whether it contains an expected term. An LLM judge is a planned upgrade.
- I wrote the questions from the same notes the system searches, so they are easier than questions a student would invent, and the four unanswerable ones are clearly off-topic. v2 will add "almost in the notes" negatives.

## Getting started

### Prerequisites

- Python 3.10 or newer
- A [Pinecone](https://www.pinecone.io/) account and API key
- An [OpenAI](https://platform.openai.com/) API key (a few dollars of credit is plenty)

### Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                 # then add your two API keys
```

Put your notes in the folder named by `NOTES_DIR` (default `./input_lecture_notes`). Use one subfolder per course to tag notes by subject:

```
input_lecture_notes/
  python/     fundamentals.pdf, lecture3.txt
  calculus/   chapter2.pdf
```

Files placed directly in the folder use their file name as the subject. Notes are not included in this repository.

> **Note:** scanned or image-only PDFs contain no extractable text and will add nothing to the index. Run OCR on them first.

### Usage

```bash
python main.py                            # chat (ingests first if the index is empty)
python main.py --ingest                   # re-upload notes after adding files
python main.py --ingest --max-pages 200   # upload only the first 200 pages (quick test)
python main.py --subject calculus         # only search one subject
python main.py --ask "What does the pass statement do?"
python main.py --delete-index             # delete the index when you're done
```

In chat, type `/sources` to show or hide citations, `/reset` to start a new session, and `/quit` to exit.

Example session:

```
You > What does RRF stand for?
Buddy > RRF stands for Reciprocal Rank Fusion. It combines ranked result lists using only rank positions...
Sources:
  1. [rag_hybrid_search_reranking.txt] RRF combines result lists using only rank positions, not raw scores...

You > What is the capital of France?
Buddy > I'm sorry, but I couldn't find information about that in your lecture notes.
```

> **Cost note:** Pinecone serverless indexes are billed for storage and usage. Run `python main.py --delete-index` when you no longer need yours.

### Run the evaluation

```bash
python evaluate.py --out my_run.json              # scores eval_questions.json
python evaluate.py --k 5 --out results_k5.json    # compare a different setting
```

Edit `eval_questions.json` to match your own notes; 15 to 20 questions is enough to compare settings.

## Project structure

```
smart-study-buddy/
├── main.py                 CLI entry point
├── evaluate.py             Evaluation entry point
├── eval_questions.json     Evaluation question set (answerable + unanswerable)
├── baseline_v1.json        Recorded v1 baseline scores and settings
├── requirements.txt
├── .env.example
└── buddy/
    ├── config.py           Settings
    ├── vectorstore.py      Embeddings + Pinecone
    ├── ingest.py           Ingestion pipeline
    ├── retrieval.py        NotesRetriever (single access point to notes)
    ├── qa.py               StudyBuddy conversational Q&A
    ├── cli.py              Chat loop and wiring
    └── evaluation.py       Scoring
```

---

## Roadmap: Version 2 (router + specialist agents)

Version 1 is one fixed chain: every request is treated as a question. Version 2 adds an **orchestrator (router)** that reads each request, decides what the student wants, and sends it to the right specialist agent. All agents share the same retrieval tool, so they all stay grounded in the notes.

```mermaid
flowchart TB
    U["Student request"] --> O{"Router / orchestrator<br/>(classifies intent)"}
    O -->|"what is a loop?"| QA["Q&A agent"]
    O -->|"quiz me on loops"| QZ["Quiz agent"]
    O -->|"summarize chapter 2"| SM["Summarizer agent"]
    QA & QZ & SM --> T["search_notes tool<br/>(NotesRetriever.search)"]
    T --> DB[("Pinecone index")]
    ING["Ingestion pipeline<br/>(unchanged, not an agent)"] --> DB
```

**Why a router and not one big agent:** each specialist gets a focused prompt and a small toolset, which keeps behavior predictable and easy to test. The router can also send easy requests to a cheaper model. The principle I'm following is to use the simplest pattern that works, and to add autonomy only where it measurably helps.

**The seam already exists.** Because all note access goes through `NotesRetriever.search()`, v2 wraps that one method as a tool and hands it to each agent:

```python
from langchain_core.tools import tool
from buddy.retrieval import format_passages_for_prompt

@tool
def search_notes(query: str, subject: str | None = None) -> str:
    """Search the student's lecture notes. Returns cited passages."""
    return format_passages_for_prompt(retriever.search(query, subject=subject))
```

**How v2 will be judged.** I'll re-run the same evaluation and report what the agents improved and what they cost in latency and tokens. Planned improvements, driven by the v1 failures above:

- **Re-ranking** (cross-encoder) and **hybrid search** (BM25 + dense with RRF) to fix ranking misses
- Better PDF text extraction or OCR for poorly extracted slides
- Maximal Marginal Relevance (MMR) to avoid near-duplicate chunks
- A larger evaluation set and an LLM judge, with "almost in the notes" negatives
- More document types (`.docx`, `.pptx`), summarized memory for long sessions, and a web interface (Streamlit or Gradio)

---

## Tech stack

[LangChain](https://www.langchain.com/) · [Pinecone](https://www.pinecone.io/) · [OpenAI](https://platform.openai.com/) · [Sentence Transformers](https://www.sbert.net/) · [pypdf](https://pypi.org/project/pypdf/)
# smart-study-buddy
