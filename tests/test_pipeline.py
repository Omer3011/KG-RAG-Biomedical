"""Fast unit tests (no network, no embedding models)."""
import hashlib
import json
from fractions import Fraction

import pytest

from kg_rag.pipeline.baseline import option_count_score
from kg_rag.pipeline.evaluate import extract_answer, sign_flip_p, strict_is_correct, wilson
from kg_rag.pipeline.kg_parse import parse_sentence
from kg_rag.pipeline.retrieval import NodeContext, Retrieval, parse_entity_response
from kg_rag.pipeline.strategies import build_context, build_prompt, jsonize, parse_options

Q = "Out of the given list, which Gene is associated with psoriasis and Takayasu's arteritis. Given list is: SHTN1, HLA-B,  SLC14A2,  BTBD9,  DTNB"
SENTS = [
    "Disease psoriasis associates Gene HLA-B and Provenance of this association is GWAS, DISEASES",
    "Disease psoriasis associates Gene HLA-B and Provenance of this association is HPO",
    "Disease Cornelia de Lange syndrome associates Gene NIPBL and Provenance of this association is OMIM",
    "Disease psoriasis presents Symptom Pruritus and Provenance of this association is NCBI PubMed",
    "Variant rs123 associates Disease psoriasis and Provenance of this association is GWAS",
    "Disease ontology identifier of psoriasis is DOID:8893",
    "something unparseable",
]


def test_parse_sentence_handles_multiword_names():
    t = parse_sentence(SENTS[2])
    assert (t.src, t.predicate, t.tgt_type, t.tgt, t.provenance) == (
        "Cornelia de Lange syndrome", "associates", "Gene", "NIPBL", ("OMIM",))


def test_parse_sentence_splits_provenance():
    assert parse_sentence(SENTS[0]).provenance == ("GWAS", "DISEASES")
    assert parse_sentence("not a triple") is None


def test_jsonize_groups_merges_and_keeps_unparsed():
    j = jsonize(SENTS)
    ps = j["Diseases"]["psoriasis"]
    assert ps["Genetic Associations"] == [{"Gene": "HLA-B", "Provenance": ["GWAS", "DISEASES", "HPO"]}]
    assert ps["Symptoms"][0]["Symptom"] == "Pruritus"
    assert ps["Variant Associations"][0]["Variant"] == "rs123"
    assert ps["Identifier"] == "DOID:8893"
    assert j["Diseases"]["Cornelia de Lange syndrome"]["Genetic Associations"][0]["Gene"] == "NIPBL"
    assert j["Other Facts"] == ["something unparseable."]


def test_parse_options():
    assert parse_options(Q) == ["SHTN1", "HLA-B", "SLC14A2", "BTBD9", "DTNB"]


def test_build_prompt_modes():
    r = Retrieval(Q, ["psoriasis"], [NodeContext("psoriasis", SENTS[:2])])
    assert build_context(0, r) == SENTS[0] + ". " + SENTS[1] + ". "
    assert json.loads(build_context(1, r))["Diseases"]["psoriasis"]
    assert "Prior knowledge:" in build_context(2, r) and "Prior knowledge:" not in build_context(1, r)
    p3 = build_prompt(3, r)
    assert p3.startswith("Context: {") and "Similar diseases tend to have similar gene associations" in p3
    assert p3.endswith("Question: " + Q)


@pytest.mark.parametrize("resp,expected", [
    ('{"Diseases": ["psoriasis", "Takayasu\'s arteritis"]}', ["psoriasis", "Takayasu's arteritis"]),
    ('```json\n{"Diseases": ["asthma"]}\n```', ["asthma"]),
    ('Sure: {"Diseases": "asthma"}', ["asthma"]),
    ('{"Diseases": []}', None),
    ("no json", None),
])
def test_parse_entity_response(resp, expected):
    assert parse_entity_response(resp) == expected


def test_strict_evaluator_matches_assignment_rule():
    assert strict_is_correct("HLA-B", '```json\n{"answer": "HLA-B"}\n```')
    assert strict_is_correct("HLA-B", '{{"answer": "HLA-B"}}')
    assert not strict_is_correct("HLA-B", "The answer is HLA-B")


def test_robust_extraction():
    opts = parse_options(Q)
    assert extract_answer('{"answer": "HLA-B"}', opts) == "HLA-B"
    assert extract_answer('{"answer": ["HLA-B"]}', opts) == "HLA-B"
    assert extract_answer("answer: HLA-B", opts) == "HLA-B"
    assert extract_answer("The gene is HLA-B.", opts) == "HLA-B"
    assert extract_answer("HLA-B or DTNB", opts) is None
    assert extract_answer("Error", opts) is None


def test_wilson_interval():
    lo, hi = wilson(50, 100)
    assert 0.40 < lo < 0.5 < hi < 0.60


def test_sign_flip_sums_within_pairs():
    # four independent wins: only the all-plus and all-minus assignments are as extreme
    assert sign_flip_p([1, 1, 1, 1], "abcd") == 2 / 16
    # the same four wins from two mirrored pairs carry less evidence
    assert sign_flip_p([1, 1, 1, 1], "aabb") == 2 / 4
    # a win and a loss inside one pair cancel; no differences at all gives p = 1
    assert sign_flip_p([1, -1], "aa") == sign_flip_p([0, 0], "ab") == 1.0
    assert sign_flip_p([Fraction(1, 2), Fraction(1, 3)], "ab") == 2 / 4


def test_option_count_baseline():
    a, b = "Disease x associates Gene HLA-B. Disease x associates Gene DTNB", "Disease y associates Gene HLA-B"
    assert option_count_score(["HLA-B", "DTNB"], "HLA-B", [a, b]) == 1
    assert option_count_score(["HLA-B", "DTNB"], "DTNB", [a, b]) == 0
    assert option_count_score(["HLA-B", "DTNB"], "DTNB", [a]) == Fraction(1, 2)
    assert option_count_score(["HLA", "BTBD9"], "HLA", [a]) == Fraction(1, 2)  # HLA is not HLA-B


def test_suffix_parts_make_up_the_original_suffix():
    r = Retrieval(Q, ["psoriasis"], [NodeContext("psoriasis", SENTS[:2])])
    full, forced, hints = (build_context(m, r) for m in (2, 5, 6))
    # the saved mode 2-4 answers and the response cache depend on this exact text
    suffix = full.split("\n", 1)[1]
    assert hashlib.sha256(suffix.encode()).hexdigest() == "520c2a9b6276c158d096a9a916ec4048dd0f774b3573a7c3d1eb85c7c368dc37"
    items = lambda ctx: ctx.split("Prior knowledge:\n")[1].split("\n")
    assert items(hints) + items(forced) == items(full)
    assert len(items(forced)) == 1 and 'never "None"' in items(forced)[0]
    assert 'never "None"' not in hints
    assert build_prompt(8, r) == "Question: " + Q
