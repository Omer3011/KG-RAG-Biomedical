"""Offline retrieval diagnostics (no LLM / API key needed).

Uses the benchmark's gold disease names in place of LLM entity extraction and
measures, for every question, whether the gold answer gene appears in the
context handed to the LLM. This upper-bounds what any prompt-formatting
strategy can achieve and motivates option-aware retrieval (mode 4).

    python scripts/retrieval_diagnostics.py
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kg_rag.pipeline import config as cfg  # noqa: E402
from kg_rag.pipeline.retrieval import KGRetriever  # noqa: E402
from kg_rag.pipeline.strategies import build_context, option_aware, parse_options  # noqa: E402


def mentions(text: str, gene: str) -> bool:
    return re.search(rf"(?<![\w-]){re.escape(gene)}(?![\w-])", text) is not None


def main():
    q = pd.read_csv(cfg.path("MCQ_PATH"))
    retriever = KGRetriever()
    rows = []
    for r in tqdm(list(q.itertuples()), desc="retrieval"):
        ret = retriever.retrieve(r.text, llm=None, entities=[r.disease_1, r.disease_2], use_given_entities=True)
        ret4 = option_aware(ret, retriever, parse_options(r.text))
        both_nodes = [n.node for n in ret.nodes]
        full = " ".join(retriever.node_context[n] for n in both_nodes)
        rows.append({
            "node_match_exact": [r.disease_1, r.disease_2] == both_nodes,
            "answer_in_kg_nodes": mentions(full, r.correct_node),
            "answer_in_kgrag_context": mentions(ret.as_text(), r.correct_node),
            "answer_in_option_aware_context": mentions(ret4.as_text(), r.correct_node),
            "kgrag_sentences": len(ret.sentences()),
            "option_aware_sentences": len(ret4.sentences()),
            "kgrag_chars": len(build_context(0, ret)),
            "json_chars": len(build_context(1, ret)),
        })
    df = pd.DataFrame(rows)
    summary = {
        "questions": len(df),
        "gold_disease_matched_to_correct_node_%": round(100 * df.node_match_exact.mean(), 1),
        "answer_present_anywhere_in_matched_nodes_%": round(100 * df.answer_in_kg_nodes.mean(), 1),
        "answer_in_KG-RAG_pruned_context_%": round(100 * df.answer_in_kgrag_context.mean(), 1),
        "answer_in_option_aware_context_%": round(100 * df.answer_in_option_aware_context.mean(), 1),
        "mean_sentences_kgrag": round(df.kgrag_sentences.mean(), 1),
        "mean_sentences_option_aware": round(df.option_aware_sentences.mean(), 1),
        "mean_context_chars_text": round(df.kgrag_chars.mean()),
        "mean_context_chars_json": round(df.json_chars.mean()),
    }
    out = cfg.path("SAVE_RESULTS_PATH") / "retrieval_diagnostics.json"
    out.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
