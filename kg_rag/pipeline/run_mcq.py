"""Run KG-RAG and the improvement strategies on the BiomixQA MCQ benchmark.

Retrieval is done once per question and shared by every mode, so the modes
are compared on identical KG facts.

Examples
--------
    python -m kg_rag.pipeline.run_mcq                    # modes 0-3, all 306 questions
    python -m kg_rag.pipeline.run_mcq --modes 0 4 --limit 20
    python -m kg_rag.pipeline.run_mcq --gold-entities    # skip LLM entity extraction (ablation)

    # suffix experiment on exactly the facts of a saved mode 0 run; check it first without an API key
    python -m kg_rag.pipeline.run_mcq --modes 5 6 7 8 --entities-from <mode 0 csv> --dry-run
"""
from __future__ import annotations

import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from . import MODES, NO_CONTEXT_MODE, OPTION_AWARE_MODES
from . import config as cfg
from .evaluate import main as evaluate_main
from .llm import FatalAPIError, QuotaExhausted
from .retrieval import KGRetriever, Retrieval
from .strategies import build_prompt, option_aware, parse_options, system_prompt


def answer_in_context(prompt: str, answer: str) -> bool:
    """Does the retrieved context mention the gold answer at all? (retrieval recall)"""
    context = prompt.rpartition("\nQuestion: ")[0]  # empty for the no-context mode
    return re.search(rf"(?<![\w-]){re.escape(answer)}(?![\w-])", context) is not None


class DryRunLLM:
    """Stands in for Gemini in ``--dry-run``: prompts are built, nothing is sent."""

    def __init__(self, model: str | None = None):
        self.model = model or cfg.config()["GEMINI_MODEL"]


def saved_entities(saved: pd.DataFrame, questions: pd.DataFrame) -> list[list[str] | None]:
    by_question = dict(zip(saved.question, saved.extracted_entities))
    absent = sum(q not in by_question for q in questions.text)
    if absent:
        raise SystemExit(f"--entities-from: {absent} of {len(questions)} questions are not in that file")
    return [json.loads(by_question[q]) for q in questions.text]


def retrieval_drift(saved: pd.DataFrame, retrievals: list[Retrieval]) -> int:
    """Questions whose rebuilt mode 0 prompt differs from the saved run (matched nodes or prompt length)."""
    rows = {r.question: r for r in saved.itertuples()}
    return sum(
        json.loads(rows[r.question].matched_nodes) != [n.node for n in r.nodes]
        or rows[r.question].prompt_chars != len(build_prompt(0, r))
        for r in retrievals
    )


def run(modes: list[int], llm, limit: int | None = None, workers: int = 8, gold_entities: bool = False,
        out_dir: Path | None = None, entities_from: Path | None = None, dry_run: bool = False) -> dict[int, Path]:
    questions = pd.read_csv(cfg.path("MCQ_PATH"))
    if limit:
        questions = questions.head(limit)
    out_dir = out_dir or cfg.path("SAVE_RESULTS_PATH")
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = pd.read_csv(entities_from, keep_default_na=False) if entities_from else None
    retriever = KGRetriever()
    start = time.time()

    def stop_for_quota(stage: str, done: int, total: int) -> dict:
        print(f"\nDaily Gemini quota exhausted during {stage} ({done}/{total} responses cached). "
              "Nothing is lost: rerun the same command after the quota resets to resume from the cache.")
        return {}

    # 1) disease-entity extraction (LLM, parallel)
    def extract(q):
        try:
            return retriever.extract_entities(q, llm)
        except (QuotaExhausted, FatalAPIError):
            raise
        except Exception as exc:  # extraction failure -> KG-RAG's question-level fallback
            print(f"\nentity extraction error: {exc}")
            return None

    if gold_entities:
        entities = [[r.disease_1, r.disease_2] for r in questions.itertuples()]
    elif saved is not None:
        entities = saved_entities(saved, questions)
    else:
        try:
            with ThreadPoolExecutor(workers) as pool:
                entities = list(tqdm(pool.map(extract, questions.text), total=len(questions),
                                     desc="entity extraction"))
        except QuotaExhausted:
            sp = cfg.system_prompts()["DISEASE_ENTITY_EXTRACTION"]
            done = sum(llm.is_cached(sp + "\nSentence : " + q, sp) for q in questions.text)
            return stop_for_quota("entity extraction", done, len(questions))

    # 2) node matching + prompt-aware pruning (CPU, sequential; embeddings cached on disk)
    retrievals: list[Retrieval] = [
        retriever.retrieve(q, llm, entities=e, use_given_entities=True)
        for q, e in tqdm(list(zip(questions.text, entities)), desc="KG retrieval")
    ]

    if saved is not None:
        drift = retrieval_drift(saved, retrievals)
        print(f"rebuilt mode 0 prompts vs {Path(entities_from).name}: {len(retrievals) - drift} match, {drift} differ"
              + (" - WARNING: new modes would not see the same facts as the saved ones" if drift else ""))

    # 3) build prompts for every (question, mode) and query the LLM in parallel
    jobs = []
    for i, ret in enumerate(retrievals):
        for mode in modes:
            r = option_aware(ret, retriever, parse_options(ret.question)) if mode in OPTION_AWARE_MODES else ret
            jobs.append((i, mode, build_prompt(mode, r)))
    # required modes (0-3) first, so a limited daily quota finishes them before the extra modes
    jobs.sort(key=lambda j: (j[1] > 3, j[0], j[1]))
    cached = sum(llm.is_cached(p, system_prompt(m)) for _, m, p in jobs) if hasattr(llm, "is_cached") else 0
    print(f"{len(jobs)} answer prompts, {cached} already cached, {len(jobs) - cached} API calls needed")
    if dry_run:
        for mode in modes:
            sizes = [len(p) for _, m, p in jobs if m == mode]
            print(f"mode {mode} ({MODES[mode]}): {len(sizes)} prompts, {sum(sizes) / len(sizes):.0f} characters on average")
        return {}

    def answer(job):
        _, mode, prompt = job
        try:
            return llm.generate(prompt, system_prompt(mode))
        except QuotaExhausted:
            return None
        except FatalAPIError:
            raise
        except Exception as exc:  # keep going; recorded as "Error" like the original script
            print(f"\nLLM error: {exc}")
            return "Error"

    with ThreadPoolExecutor(workers) as pool:
        outputs = list(tqdm(pool.map(answer, jobs), total=len(jobs), desc="answer generation"))
    if any(o is None for o in outputs):
        return stop_for_quota("answer generation", sum(o is not None for o in outputs), len(outputs))

    files = {}
    model_tag = "_".join(llm.model.split("-"))
    for mode in modes:
        rows = []
        for (i, m, prompt), out in zip(jobs, outputs):
            if m != mode:
                continue
            q = questions.iloc[i]
            rows.append({
                "question": q.text,
                "correct_answer": q.correct_node,
                "llm_answer": out,
                "extracted_entities": json.dumps(retrievals[i].entities),
                "matched_nodes": json.dumps([n.node for n in retrievals[i].nodes]),
                "context_has_answer": answer_in_context(prompt, q.correct_node),
                "prompt_chars": len(prompt),
            })
        path = out_dir / f"{model_tag}_kg_rag_based_mcq_{mode}.csv"
        pd.DataFrame(rows).to_csv(path, index=False)
        files[mode] = path
        print(f"mode {mode} ({MODES[mode]}): saved {path}")
    print(f"Completed in {(time.time() - start) / 60:.1f} min ({getattr(llm, 'calls', '?')} uncached API calls)")
    return files


def main(argv=None):
    try:
        _main(argv)
    except FatalAPIError as exc:
        raise SystemExit(f"Fatal Gemini API error, nothing was written: {exc}")


def _main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modes", type=int, nargs="+", default=[0, 1, 2, 3], choices=sorted(MODES))
    ap.add_argument("--model", default=None, help="Gemini model id (default: GEMINI_MODEL in config.yaml)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N questions (smoke test)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--rpm", type=float, default=None, help="requests/minute cap (default: GEMINI_RPM)")
    ap.add_argument("--gold-entities", action="store_true", help="use the dataset's gold disease names")
    ap.add_argument("--entities-from", type=Path, default=None, metavar="CSV",
                    help="reuse the disease names saved in an earlier mode 0 CSV instead of extracting them again")
    ap.add_argument("--dry-run", action="store_true",
                    help="build and check the prompts, then stop (no API key; needs --entities-from or --gold-entities)")
    ap.add_argument("--free-tier", action="store_true",
                    help="pace for a free Gemini key (8 req/min, 2 workers); stops cleanly when the daily "
                         "quota runs out - rerun the same command later to resume from the cache")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--no-eval", action="store_true")
    args = ap.parse_args(argv)
    if args.gold_entities and args.entities_from:
        ap.error("--gold-entities and --entities-from are mutually exclusive")
    if args.dry_run:
        if not (args.gold_entities or args.entities_from):
            ap.error("--dry-run needs --entities-from or --gold-entities")
        run(args.modes, DryRunLLM(args.model), args.limit, args.workers, args.gold_entities, args.out_dir,
            args.entities_from, dry_run=True)
        return
    if args.free_tier:
        args.rpm = args.rpm or 8
        args.workers = min(args.workers, 2)

    from .llm import GeminiLLM
    llm = GeminiLLM(model=args.model, rpm=args.rpm)
    files = run(args.modes, llm, args.limit, args.workers, args.gold_entities, args.out_dir, args.entities_from)
    if not files:
        raise SystemExit(2)
    if not args.no_eval:
        evaluate_main([str(next(iter(files.values())).parent)])


if __name__ == "__main__":
    main()
