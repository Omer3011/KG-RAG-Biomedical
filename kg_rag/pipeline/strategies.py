"""Context post-processing strategies (Figure 2 of the assignment).

All strategies receive the *same* retrieved KG facts and differ only in how
they are presented to the LLM, so accuracy differences are attributable to
the presentation alone (modes 4 and 7 additionally change retrieval, and mode
8 is a control without any context).
"""
from __future__ import annotations

import json
import re

from . import NO_CONTEXT_MODE
from . import config as cfg
from .kg_parse import parse_sentence, section_of
from .retrieval import KGRetriever, NodeContext, Retrieval


_IDENTIFIER = re.compile(r"^Disease ontology identifier of (.+) is (\S+)$")


def parse_options(question: str) -> list[str]:
    """Extract the candidate answers from '... Given list is: A, B, C'."""
    m = re.search(r"Given list is:\s*(.+)$", question, re.S)
    if not m:
        return []
    return [o.strip() for o in m.group(1).split(",") if o.strip()]


def jsonize(sentences: list[str]) -> dict:
    """Strategy I: structure the retrieved text as nested JSON grouped by disease.

    Duplicate facts are merged (provenances unioned); facts that cannot be
    parsed are kept verbatim under "Other Facts" so no information is lost.
    """
    diseases: dict[str, dict[str, dict[str, dict]]] = {}
    other: list[str] = []
    for sentence in sentences:
        triple = parse_sentence(sentence)
        ident = _IDENTIFIER.match(sentence.strip()) if triple is None else None
        if ident:
            diseases.setdefault(ident.group(1), {})["Identifier"] = ident.group(2).rstrip(".")
            continue
        if triple is None:
            if sentence.strip():
                other.append(sentence.strip().rstrip(".") + ".")
            continue
        disease, section, partner_type, partner = section_of(triple)
        entries = diseases.setdefault(disease, {}).setdefault(section, {})
        entry = entries.setdefault(partner, {partner_type: partner, "Provenance": []})
        for p in triple.provenance:
            if p not in entry["Provenance"]:
                entry["Provenance"].append(p)
    structured: dict = {
        "Diseases": {
            d: {section: (entries if isinstance(entries, str) else list(entries.values()))
                for section, entries in sections.items()}
            for d, sections in diseases.items()
        }
    }
    if other:
        structured["Other Facts"] = other
    return structured


def prior_knowledge_suffix(hints: bool = True, forced_choice: bool = True) -> str:
    prior = cfg.prior_knowledge()
    items = (prior["hints"] if hints else []) + ([prior["forced_choice"]] if forced_choice else [])
    return "Prior knowledge:\n" + "\n".join(f"- {item}" for item in items)


def build_context(mode: int, retrieval: Retrieval) -> str:
    if mode == 0:
        return retrieval.as_text()
    if mode == 1:
        return json.dumps(jsonize(retrieval.sentences()), indent=2, ensure_ascii=False)
    if mode in (2, 7):
        return retrieval.as_text() + "\n" + prior_knowledge_suffix()
    if mode == 5:
        return retrieval.as_text() + "\n" + prior_knowledge_suffix(hints=False)
    if mode == 6:
        return retrieval.as_text() + "\n" + prior_knowledge_suffix(forced_choice=False)
    if mode in (3, 4):
        return json.dumps(jsonize(retrieval.sentences()), indent=2, ensure_ascii=False) + "\n" + prior_knowledge_suffix()
    raise ValueError(f"unknown mode {mode}")


def option_aware(retrieval: Retrieval, retriever: KGRetriever, options: list[str]) -> Retrieval:
    """Modes 4 and 7: add every fact of the matched nodes that mentions a candidate answer.

    KG-RAG prunes context by similarity to the *whole question*, which often
    drops the one fact that matters ("Disease X associates Gene <answer>").
    The answer options are part of the prompt, so retrieving facts that
    mention them is still purely prompt-aware retrieval.
    """
    nodes = []
    for n in retrieval.nodes:
        extra = [s for s in retriever.option_sentences(n.node, options) if s not in n.sentences]
        nodes.append(NodeContext(n.node, n.sentences + extra))
    return Retrieval(retrieval.question, retrieval.entities, nodes)


def system_prompt(mode: int) -> str:
    # both prompts are the original repo's; the second one does not refer to a context
    return cfg.system_prompts()["MCQ_QUESTION_PROMPT_BASED" if mode == NO_CONTEXT_MODE else "MCQ_QUESTION"]


def build_prompt(mode: int, retrieval: Retrieval) -> str:
    if mode == NO_CONTEXT_MODE:
        return "Question: " + retrieval.question
    # Same "Context: ... Question: ..." template as the original run_mcq_qa.py
    return "Context: " + build_context(mode, retrieval) + "\n" + "Question: " + retrieval.question
