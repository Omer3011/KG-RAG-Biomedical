"""End-to-end runs of the benchmark runner with a fake LLM and retriever (no network, no models)."""
import json

import pandas as pd
import pytest

from kg_rag.pipeline import evaluate, run_mcq
from kg_rag.pipeline.retrieval import NodeContext, Retrieval


class FakeRetriever:
    def retrieve(self, question, llm, entities=None, use_given_entities=False):
        return Retrieval(question, entities, [NodeContext("d", ["Disease d associates Gene ABC"])])

    def extract_entities(self, question, llm):
        return ["extracted"]

    def option_sentences(self, node, options):
        return [f"Disease d associates Gene {o}" for o in options]


class FakeLLM:
    model = "fake-model"

    def __init__(self):
        self.seen = []

    def generate(self, prompt, system_prompt):
        self.seen.append((prompt, system_prompt))
        return '{"answer": "None"}'


@pytest.fixture(autouse=True)
def fake_retriever(monkeypatch):
    monkeypatch.setattr(run_mcq, "KGRetriever", FakeRetriever)


def test_followup_modes_reuse_saved_entities(tmp_path, capsys, monkeypatch):
    base = run_mcq.run([0], FakeLLM(), limit=3, out_dir=tmp_path)[0]
    monkeypatch.delattr(FakeRetriever, "extract_entities")  # a second extraction would now fail
    llm = FakeLLM()
    files = run_mcq.run([5, 6, 7, 8], llm, limit=3, out_dir=tmp_path, entities_from=base)
    assert "3 match, 0 differ" in capsys.readouterr().out
    assert sorted(files) == [5, 6, 7, 8] and len(llm.seen) == 12
    out = {m: pd.read_csv(f, keep_default_na=False) for m, f in files.items()}
    assert all(json.loads(e) == ["extracted"] for e in out[5].extracted_entities)
    assert out[7].context_has_answer.all()       # option-aware retrieval adds the answer's fact
    assert not out[8].context_has_answer.any()   # the options in the question do not count as context
    no_context = [s for p, s in llm.seen if p.startswith("Question: ")]
    assert len(no_context) == 3 and all("Context" not in s for s in no_context)


def test_drift_from_the_saved_run_is_reported(tmp_path, capsys):
    base = run_mcq.run([0], FakeLLM(), limit=2, out_dir=tmp_path)[0]
    df = pd.read_csv(base)
    df.loc[0, "prompt_chars"] += 1
    df.to_csv(base, index=False)
    run_mcq.run([5], FakeLLM(), limit=2, out_dir=tmp_path, entities_from=base, dry_run=True)
    assert "1 match, 1 differ - WARNING" in capsys.readouterr().out


def test_dry_run_writes_nothing_and_needs_entities(tmp_path):
    run_mcq.main(["--modes", "0", "8", "--limit", "2", "--gold-entities", "--dry-run", "--out-dir", str(tmp_path)])
    assert not list(tmp_path.iterdir())
    with pytest.raises(SystemExit):
        run_mcq.main(["--dry-run"])


def test_contrasts_cover_only_modes_that_were_run(tmp_path):
    run_mcq.run([0, 2, 5], FakeLLM(), limit=4, out_dir=tmp_path)
    df = pd.read_csv(tmp_path / "fake_model_kg_rag_based_mcq_5.csv", keep_default_na=False)
    df.loc[0, "llm_answer"] = json.dumps({"answer": df.correct_answer[0]})
    df.to_csv(tmp_path / "fake_model_kg_rag_based_mcq_5.csv", index=False)
    rows = {(r["mode"], r["reference"]): r for r in evaluate.contrasts(tmp_path)}
    assert set(rows) == {(2, 5), (5, 0)}
    assert (rows[5, 0]["wins"], rows[5, 0]["losses"], rows[5, 0]["delta"]) == (1, 0, 25.0)
    assert (rows[2, 5]["wins"], rows[2, 5]["losses"]) == (0, 1)
