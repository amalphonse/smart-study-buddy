"""Baseline evaluation: score the Study Buddy against a question set.

Each question is asked in a fresh session. Three checks:

  retrieval_hit  answerable questions: an expected keyword appears in the retrieved passages
  answer_hit     answerable questions: an expected keyword appears in the answer
  refused        unanswerable questions: the buddy says it couldn't find it in the notes

Keyword matching is crude but cheap and repeatable, which is what a v1-vs-v2
comparison needs. Swap in an LLM judge or RAGAS later if you want finer scores.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class EvalCase:
    question: str
    answerable: bool = True
    expected_keywords: list[str] = field(default_factory=list)
    subject: str | None = None


@dataclass
class EvalResult:
    question: str
    answerable: bool
    answer: str
    sources: list[str]
    retrieval_hit: bool | None
    answer_hit: bool | None
    refused: bool | None
    seconds: float


def load_cases(path: str | Path) -> list[EvalCase]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [EvalCase(**item) for item in data]


def _contains_any(text: str, keywords: list[str]) -> bool:
    text = text.lower()
    return any(k.lower() in text for k in keywords)


def run_case(buddy, case: EvalCase) -> EvalResult:
    buddy.reset()
    start = time.perf_counter()
    answer = buddy.ask(case.question)
    elapsed = time.perf_counter() - start
    retrieved = " ".join(p.text for p in answer.sources)

    if case.answerable:
        retrieval_hit = _contains_any(retrieved, case.expected_keywords)
        answer_hit = answer.found and _contains_any(answer.text, case.expected_keywords)
        refused = None
    else:
        retrieval_hit = answer_hit = None
        refused = not answer.found

    return EvalResult(
        question=case.question,
        answerable=case.answerable,
        answer=answer.text,
        sources=[p.location for p in answer.sources],
        retrieval_hit=retrieval_hit,
        answer_hit=answer_hit,
        refused=refused,
        seconds=round(elapsed, 2),
    )


def _rate(values: list[bool]) -> float | None:
    return round(sum(values) / len(values), 3) if values else None


def summarize(results: list[EvalResult]) -> dict:
    answerable = [r for r in results if r.answerable]
    unanswerable = [r for r in results if not r.answerable]
    return {
        "questions": len(results),
        "retrieval_hit_rate": _rate([r.retrieval_hit for r in answerable]),
        "answer_hit_rate": _rate([r.answer_hit for r in answerable]),
        "refusal_rate": _rate([r.refused for r in unanswerable]),
        "avg_seconds": round(sum(r.seconds for r in results) / len(results), 2) if results else None,
    }


def evaluate(buddy, cases: list[EvalCase]) -> tuple[dict, list[EvalResult]]:
    results = []
    for i, case in enumerate(cases, 1):
        r = run_case(buddy, case)
        if r.answerable:
            mark = f"retrieval={'Y' if r.retrieval_hit else 'N'} answer={'Y' if r.answer_hit else 'N'}"
        else:
            mark = f"refused={'Y' if r.refused else 'N'}"
        print(f"  [{i}/{len(cases)}] {mark}  {case.question}")
        results.append(r)
    return summarize(results), results


def save_report(path: str | Path, summary: dict, results: list[EvalResult], settings: dict) -> None:
    report = {"settings": settings, "summary": summary, "results": [asdict(r) for r in results]}
    Path(path).write_text(json.dumps(report, indent=2), encoding="utf-8")
