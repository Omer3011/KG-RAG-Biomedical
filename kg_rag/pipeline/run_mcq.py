"""Run KG-RAG and the improvement strategies on the BiomixQA MCQ benchmark.

Retrieval is done once per question and shared by every mode, so the modes
are compared on identical KG facts.

Examples
--------
    python -m kg_rag.pipeline.run_mcq                    # modes 0-3, all 306 questions
    python -m kg_rag.pipeline.run_mcq --modes 0 4 --limit 20
    python -m kg_rag.pipeline.run_mcq --gold-entities    # skip LLM entity extraction (ablation)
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

from . import MODES
from . import config as cfg
from .evaluate import main as evaluate_main
from .llm import FatalAPIError, QuotaExhausted
from .retrieval import KGRetriever, Retrieval
from .strategies import build_prompt, option_aware, parse_options


def answer_in_context(prompt: str, answer: str) -> bool:
    """Does the retrieved context mention the gold answer at all? (retrieval recall)"""
    context = prompt.split("\nQuestion: ")[0]
    return re.search(rf"(?<![\w-]){re.escape(answer)}(?![\w-])", context) is not None


def run(modes: list[int], llm, limit: int | None = None, workers: int = 8, gold_entities: bool = False,
        out_dir: Path | None = None) -> dict[int, Path]:
    questions = pd.read_csv(cfg.path("MCQ_PATH"))
    if limit:
        questions = questions.head(limit)
    out_dir = out_dir or cfg.path("SAVE_RESULTS_PATH")
    out_dir.mkdir(parents=True, exist_ok=True)
    retriever = KGRetriever()
    system_prompt = cfg.system_prompts()["MCQ_QUESTION"]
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

    # 3) build prompts for every (question, mode) and query the LLM in parallel
    jobs = []
    for i, ret in enumerate(retrievals):
        for mode in modes:
            r = option_aware(ret, retriever, parse_options(ret.question)) if mode == 4 else ret
            jobs.append((i, mode, build_prompt(mode, r)))
    # required modes (0-3) first, so a limited daily quota finishes them before the extra mode 4
    jobs.sort(key=lambda j: (j[1] == 4, j[0], j[1]))
    cached = sum(llm.is_cached(p, system_prompt) for _, _, p in jobs) if hasattr(llm, "is_cached") else 0
    print(f"{len(jobs)} answer prompts, {cached} already cached, {len(jobs) - cached} API calls needed")

    def answer(job):
        _, _, prompt = job
        try:
            return llm.generate(prompt, system_prompt)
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
    ap.add_argument("--free-tier", action="store_true",
                    help="pace for a free Gemini key (8 req/min, 2 workers); stops cleanly when the daily "
                         "quota runs out - rerun the same command later to resume from the cache")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--no-eval", action="store_true")
    args = ap.parse_args(argv)
    if args.free_tier:
        args.rpm = args.rpm or 8
        args.workers = min(args.workers, 2)

    from .llm import GeminiLLM
    llm = GeminiLLM(model=args.model, rpm=args.rpm)
    files = run(args.modes, llm, args.limit, args.workers, args.gold_entities, args.out_dir)
    if not files:
        raise SystemExit(2)
    if not args.no_eval:
        evaluate_main([str(next(iter(files.values())).parent)])


if __name__ == "__main__":
    main()
