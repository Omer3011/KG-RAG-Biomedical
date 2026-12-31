"""Score MCQ outputs.

Two metrics are reported:

* ``strict`` - byte-for-byte the rule in ``data/assignment_results/evaluate_gemini.py``
  (the official assignment evaluator), kept for comparability.
* ``robust`` - tolerant answer extraction (JSON / "answer:" field / single
  option mentioned), case-insensitive match. The gap between the two shows
  how much "accuracy" is really output-format compliance.

Also reports 95% Wilson intervals and two paired tests of every mode against
the baseline: an exact McNemar test over questions, and an exact sign-flip test
over disease pairs. BiomixQA asks most pairs in both orders (A,B and B,A), so
questions are not independent and the pair-level test is the one to trust.

    python -m kg_rag.pipeline.evaluate [results_dir]
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest

from . import MODES
from . import config as cfg
from .strategies import parse_options


def strict_is_correct(correct: str, llm_answer) -> bool:
    """Exact copy of the assignment's evaluate_gemini.py rule."""
    try:
        return correct == json.loads(
            llm_answer.replace("```", "").replace("\n", "").replace("json", "")
            .replace("{{", "{").replace("}}", "}").split("}")[0] + "}"
        )["answer"]
    except Exception:
        return False


def extract_answer(llm_answer, options: list[str]) -> str | None:
    if not isinstance(llm_answer, str) or llm_answer == "Error":
        return None
    text = llm_answer.replace("{{", "{").replace("}}", "}")
    for blob in re.findall(r"\{[^{}]*\}", text, re.S):
        try:
            ans = json.loads(blob).get("answer")
        except (json.JSONDecodeError, AttributeError):
            continue
        if isinstance(ans, list) and ans:
            ans = ans[0]
        if isinstance(ans, str):
            return ans.strip()
    m = re.search(r'"?answer"?\s*[:=]\s*"?([A-Za-z0-9\-_.]+)', text, re.I)
    if m:
        return m.group(1).strip()
    mentioned = [o for o in options if re.search(rf"(?<![\w-]){re.escape(o)}(?![\w-])", text)]
    return mentioned[0] if len(mentioned) == 1 else None


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (centre - half, centre + half)


def score_file(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["strict_correct"] = [strict_is_correct(c, a) for c, a in zip(df.correct_answer, df.llm_answer)]
    df["parsed_answer"] = [extract_answer(a, parse_options(q)) for q, a in zip(df.question, df.llm_answer)]
    df["robust_correct"] = [
        isinstance(p, str) and p.strip().lower() == str(c).strip().lower()
        for p, c in zip(df.parsed_answer, df.correct_answer)
    ]
    return df


def mcnemar(base: pd.Series, other: pd.Series) -> float:
    b = int((base & ~other).sum())
    c = int((~base & other).sum())
    return 1.0 if b + c == 0 else binomtest(c, b + c, 0.5).pvalue


def pair_keys(questions) -> list:
    """Unordered disease pair of each question (the question itself if it is not in the benchmark)."""
    b = pd.read_csv(cfg.path("MCQ_PATH"))
    pairs = {t: tuple(sorted(p)) for t, p in zip(b.text, zip(b.disease_1, b.disease_2))}
    return [pairs.get(q, q) for q in questions]


def sign_flip_p(diffs, keys) -> float:
    """Exact two-sided sign-flip test on per-question score differences summed within each key."""
    totals = defaultdict(Fraction)
    for d, key in zip(diffs, keys):
        totals[key] += Fraction(d)
    scale = math.lcm(*(t.denominator for t in totals.values()))
    sizes = [abs(int(t * scale)) for t in totals.values() if t]
    observed = abs(sum(int(t * scale) for t in totals.values()))
    ways = {0: 1}  # signed sum -> number of sign assignments reaching it
    for size in sizes:
        step = defaultdict(int)
        for total, count in ways.items():
            step[total + size] += count
            step[total - size] += count
        ways = step
    return sum(c for total, c in ways.items() if abs(total) >= observed) / 2 ** len(sizes)


def find_outputs(results_dir: Path) -> dict[int, Path]:
    found = {}
    for mode in MODES:
        hits = sorted(results_dir.glob(f"*_kg_rag_based_mcq_{mode}.csv"))
        if hits:
            found[mode] = hits[-1]
    return found


def evaluate(results_dir: Path) -> dict:
    outputs = find_outputs(results_dir)
    if not outputs:
        raise SystemExit(f"No *_kg_rag_based_mcq_<mode>.csv files in {results_dir}")
    scored = {m: score_file(p) for m, p in outputs.items()}
    summary = {}
    for mode, df in scored.items():
        n = len(df)
        k = int(df.robust_correct.sum())
        row = {
            "name": MODES[mode],
            "file": outputs[mode].name,
            "n": n,
            "strict_accuracy": round(100 * df.strict_correct.mean(), 2),
            "robust_accuracy": round(100 * k / n, 2),
            "robust_ci95": [round(100 * x, 1) for x in wilson(k, n)],
            "unparseable": int(df.parsed_answer.isna().sum()),
            "errors": int((df.llm_answer == "Error").sum()),
        }
        if "context_has_answer" in df:
            row["context_answer_recall"] = round(100 * df.context_has_answer.mean(), 2)
        if 0 in scored and mode != 0 and len(scored[0]) == n:
            row["delta_vs_baseline"] = round(row["robust_accuracy"] - 100 * scored[0].robust_correct.mean(), 2)
            row["mcnemar_p_vs_baseline"] = round(mcnemar(scored[0].robust_correct, df.robust_correct), 4)
            diffs = df.robust_correct.astype(int) - scored[0].robust_correct.astype(int)
            row["pair_level_p_vs_baseline"] = round(sign_flip_p(diffs.tolist(), pair_keys(df.question)), 4)
        summary[mode] = row
    return summary


def to_markdown(summary: dict) -> str:
    lines = [
        "| Mode | Strategy | Accuracy (official) | Accuracy (robust) | 95% CI | Δ vs KG-RAG | McNemar p | Pair-level p | Answer in context |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for mode, r in sorted(summary.items()):
        delta = f"{r['delta_vs_baseline']:+.1f}" if "delta_vs_baseline" in r else "–"
        p = str(r.get("mcnemar_p_vs_baseline", "–"))
        pair_p = str(r.get("pair_level_p_vs_baseline", "–"))
        recall = f"{r['context_answer_recall']:.1f}%" if "context_answer_recall" in r else "–"
        lo, hi = r["robust_ci95"]
        lines.append(
            f"| {mode} | {r['name']} | {r['strict_accuracy']:.1f}% | **{r['robust_accuracy']:.1f}%** | "
            f"{lo}–{hi} | {delta} | {p} | {pair_p} | {recall} |"
        )
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results_dir", nargs="?", default=str(cfg.path("SAVE_RESULTS_PATH")))
    args = ap.parse_args(argv)
    results_dir = Path(args.results_dir)
    summary = evaluate(results_dir)
    (results_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
    table = to_markdown(summary)
    (results_dir / "results_table.md").write_text(table + "\n", encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
