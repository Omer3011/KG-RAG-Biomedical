"""Option-count baseline and retrieval-ceiling breakdown (offline: no API key or embedding models).

The baseline answers a question *without* asking an LLM to answer it: pick the option that is
mentioned by the most matched disease nodes, splitting ties evenly. It reuses the ``matched_nodes``
saved by mode 0, so the LLM's only contribution is the disease-entity extraction. Like mode 4 it
uses the answer options, and it reads the full (unpruned) facts of each matched node.

The ceiling breakdown explains the questions whose answer is in none of the matched nodes.

    python -m kg_rag.pipeline.baseline [results_dir]
"""
from __future__ import annotations

import argparse
import json
import re
from fractions import Fraction
from pathlib import Path

import pandas as pd

from . import config as cfg
from .evaluate import find_outputs, pair_keys, score_file, sign_flip_p, wilson
from .strategies import parse_options

OUTPUT = "option_count_baseline.json"


def mentions(text: str, name: str) -> bool:
    # the substring test is a cheap pre-filter for the whole-token regex
    return name in text and re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", text) is not None


def option_count_score(options: list[str], answer: str, contexts: list[str]) -> Fraction:
    """Expected score (0..1) of picking the option mentioned by most contexts, ties split evenly."""
    counts = {o: sum(mentions(c, o) for c in contexts) for o in options}
    best = max(counts.values(), default=0)
    top = [o for o in options if counts[o] == best]
    return Fraction(int(answer in top), len(top)) if top else Fraction(0)


def analyse(results_dir: Path) -> dict:
    outputs = find_outputs(results_dir)
    if 0 not in outputs:
        raise SystemExit(f"The baseline needs the mode 0 output (matched_nodes) in {results_dir}")
    scored = {m: score_file(p) for m, p in outputs.items()}
    base = scored[0]
    kg = pd.read_csv(cfg.path("NODE_CONTEXT_PATH")).drop_duplicates("node_name", keep="first")
    context = dict(zip(kg.node_name, kg.node_context))
    benchmark = pd.read_csv(cfg.path("MCQ_PATH")).set_index("text")

    scores, missing = [], {"total": 0, "both_diseases_matched_exactly": 0, "disease_name_not_in_kg": 0, "other": 0}
    for r in base.itertuples():
        nodes = set(json.loads(r.matched_nodes))
        contexts = [context[n] for n in nodes]
        scores.append(option_count_score(parse_options(r.question), r.correct_answer, contexts))
        if any(mentions(c, r.correct_answer) for c in contexts):
            continue
        gold = {benchmark.disease_1[r.question], benchmark.disease_2[r.question]}
        missing["total"] += 1
        if gold == nodes:
            missing["both_diseases_matched_exactly"] += 1
        elif not gold <= context.keys():
            missing["disease_name_not_in_kg"] += 1
        else:
            missing["other"] += 1

    n, k = len(scores), sum(scores)
    keys = pair_keys(base.question)
    return {
        "name": "option_count",
        "n": n,
        "accuracy": round(float(100 * k / n), 2),
        "ci95": [round(100 * x, 1) for x in wilson(float(k), n)],
        "tied_questions": sum(s.denominator > 1 for s in scores),
        "modes_vs_option_count": {
            m: {
                "delta": round(float(100 * (int(df.robust_correct.sum()) - k) / n), 2),
                "pair_level_p": round(sign_flip_p([int(c) - s for c, s in zip(df.robust_correct, scores)], keys), 4),
            }
            for m, df in scored.items() if list(df.question) == list(base.question)
        },
        "answer_missing_from_matched_nodes": missing,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results_dir", nargs="?", default=str(cfg.path("SAVE_RESULTS_PATH")))
    results_dir = Path(ap.parse_args(argv).results_dir)
    text = json.dumps(analyse(results_dir), indent=2)
    (results_dir / OUTPUT).write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
