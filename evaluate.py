#!/usr/bin/env python3
"""Score the Study Buddy against a question set and save a JSON report.

    python evaluate.py                                  # uses eval_questions.json
    python evaluate.py --k 5 --out results_k5.json      # try a different setting
"""

import argparse
from dataclasses import asdict

from buddy.cli import build_buddy
from buddy.config import EMBEDDING_OPTIONS, Settings
from buddy.evaluation import evaluate, load_cases, save_report


def main():
    d = Settings.from_env()
    p = argparse.ArgumentParser(description="Evaluate the Smart Study Buddy")
    p.add_argument("--questions", default="eval_questions.json")
    p.add_argument("--out", default="eval_results.json")
    p.add_argument("--index", default=d.index_name)
    p.add_argument("--embeddings", choices=EMBEDDING_OPTIONS, default=d.embeddings)
    p.add_argument("--model", default=d.llm_model)
    p.add_argument("--k", type=int, default=d.k)
    args = p.parse_args()

    settings = d
    settings.index_name, settings.embeddings = args.index, args.embeddings
    settings.llm_model, settings.k = args.model, args.k

    cases = load_cases(args.questions)
    buddy = build_buddy(settings)
    print(f"\nEvaluating {len(cases)} questions (model={settings.llm_model}, k={settings.k})")
    summary, results = evaluate(buddy, cases)

    print("\nSummary")
    for key, value in summary.items():
        print(f"  {key:20} {value}")
    save_report(args.out, summary, results, asdict(settings))
    print(f"\n[ok] Full report saved to {args.out}")


if __name__ == "__main__":
    main()
