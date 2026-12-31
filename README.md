# KG-RAG++: Knowledge-Graph RAG for Biomedical Question Answering

[![tests](https://github.com/Omer3011/KG-RAG-Biomedical/actions/workflows/tests.yml/badge.svg)](https://github.com/Omer3011/KG-RAG-Biomedical/actions/workflows/tests.yml)

Reproduction and extension of **KG-RAG** ([Soman et al., 2024](https://arxiv.org/abs/2311.17330)) on the
[BiomixQA](https://huggingface.co/datasets/kg-rag/BiomixQA) multiple-choice benchmark with Google Gemini, done for the
ELL881/AIL821 *Large Language Models* course at IIT Delhi (Sem-I 2024-25).

KG-RAG answers biomedical questions by pulling facts from the SPOKE knowledge graph (27M nodes, 53M edges) into the
LLM prompt. This project:

1. **Re-implements the KG-RAG pipeline** as a small, tested Python package that replaces the 2023-era
   LangChain/Chroma stack and caches embeddings and LLM responses, so the full 306-question benchmark reruns on a
   laptop CPU.
2. **Implements three context post-processing strategies**: JSON-structured context, a prior-knowledge suffix, and the
   two combined.
3. **Diagnoses the retrieval bottleneck** and adds a fourth, option-aware retrieval variant.
4. **Evaluates rigorously**. It reports the official metric next to a format-robust metric, with 95% Wilson
   intervals, paired McNemar tests and a pair-level test (most disease pairs are asked in both orders, so questions
   are not independent), because 306 questions is too few to trust a ±2-point difference.
5. **Compares against a baseline with no answer LLM** that picks the option mentioned by the most matched diseases. No
   mode beats it significantly.

<!-- RESULTS:START -->
### Results (gemini-3.5-flash-lite, 306 questions)

![accuracy](report/accuracy.png)

| Mode | Strategy | Accuracy (official) | Accuracy (robust) | 95% CI | Δ vs KG-RAG | McNemar p | Pair-level p | Answer in context |
|---|---|---|---|---|---|---|---|---|
| 0 | kg_rag | 85.3% | **85.3%** | 80.9–88.8 | – | – | – | 86.3% |
| 1 | kg_rag_json | 83.0% | **83.0%** | 78.4–86.8 | -2.3 | 0.0923 | 0.1191 | 86.3% |
| 2 | kg_rag_prior | 89.9% | **89.9%** | 86.0–92.8 | +4.6 | 0.0013 | 0.0073 | 86.3% |
| 3 | kg_rag_json_prior | 87.6% | **87.6%** | 83.4–90.8 | +2.3 | 0.1671 | 0.2335 | 86.3% |
| 4 | kg_rag_option_aware | 89.2% | **89.2%** | 85.2–92.2 | +3.9 | 0.0169 | 0.0415 | 90.2% |

Best variant: **II. Prior knowledge**, 89.9% vs 85.3% for the KG-RAG baseline. A baseline with no answer LLM, which picks the option mentioned by the most matched diseases, scores 87.9%. The full write-up is in [report/report.pdf](report/report.pdf).
<!-- RESULTS:END -->

## How it works

```
question ─► (1) disease NER (Gemini, JSON) ─► (2) match to SPOKE disease nodes (MiniLM cosine)
         ─► (3) fetch each node's KG facts  ─► (4) prompt-aware pruning (PubMedBERT similarity,
              75th percentile & ≥0.5, ≤150 facts) ─► (5) format context (strategy) ─► Gemini ─► {"answer": ...}
```

| Mode | Strategy | What changes |
|---|---|---|
| 0 | **KG-RAG baseline** | Facts as sentences: *"Disease psoriasis associates Gene HLA-B."* |
| 1 | **Structured (JSON) context** | Facts are parsed back into typed triples and regrouped as `Diseases → psoriasis → Genetic Associations → [{Gene, Provenance}]`. Duplicates are merged, and nothing is dropped: the parser covers 99.3% of KG sentences, and the rest are kept verbatim. |
| 2 | **Prior-knowledge suffix** | Domain and task priors are appended after the context, e.g. *"Similar diseases tend to have similar gene associations"* ([prior_knowledge.yaml](prior_knowledge.yaml)). |
| 3 | **JSON + prior knowledge** | Aggregation of 1 and 2. |
| 4 | **Option-aware retrieval** *(extra)* | Mode 3 plus every KG fact of the matched diseases that mentions one of the answer options. This targets the retrieval failure measured below. |

All modes share **one retrieval per question**, so differences between modes 0–3 come only from how the context is
presented.

## Follow-up experiment: what in the suffix helps?

*Implemented and tested, not run yet, so there are no results for modes 5–8.*

Mode 2 gains 4.6 points, but its suffix mixes biomedical hints with the instruction to always pick one of the listed
options. These modes separate the two and fill two other gaps:

| Mode | Strategy | What it tests |
|---|---|---|
| 5 | Mode 0 + only the always-pick-an-option instruction | Is the gain just the model no longer answering "None"? |
| 6 | Mode 0 + only the other three hints | Do the hints help by themselves? |
| 7 | Option-aware retrieval + mode 2 | The two best ideas combined, without JSON |
| 8 | No context, question only | How much the model already knows |

Two comparisons are primary, chosen before running: mode 2 vs 5 and mode 5 vs 0. The rest are exploratory.
The split is not perfectly clean: the third hint also nudges the model towards a listed gene, so a gain in mode 6 would
need a closer look.
`--entities-from` reuses the disease names of the saved mode 0 run and checks that the rebuilt prompts match it, so
the new modes see the same facts. Check first with `--dry-run` (no API key), then drop that flag:

```powershell
python -m kg_rag.pipeline.run_mcq --modes 5 6 7 8 --entities-from data/assignment_results/gemini_3.5_flash_lite_kg_rag_based_mcq_0.csv --dry-run
```

The run needs 1,224 Gemini calls (add `--free-tier` for a free key). It writes one CSV per mode, updates the metrics and
saves the comparisons to `data/assignment_results/contrasts.md`.

## Engineering notes

- **Faithful port, lighter stack.** [`kg_rag/pipeline/retrieval.py`](kg_rag/pipeline/retrieval.py) uses the same
  models, thresholds and ordering as the original `retrieve_context`. The Chroma store is replaced with an
  equivalent in-memory cosine top-1 search over the 6,304 disease nodes. MiniLM embeddings are L2-normalised, so the
  ranking is identical.
- **Bugs found and fixed in the starter code.**
  - `temperature` was accepted but never passed to Gemini, so runs were not deterministic.
  - The evaluator returns *wrong* for any answer that is not strict JSON.
  - `gemini-1.5-flash` has been retired by Google and the 2.5 family is closed to new keys, so the model id is
    configurable. The default is `gemini-3.5-flash-lite`, because the free tier allows only 20 requests a day for
    `gemini-3.5-flash`.
  - Gemini's default "thinking" is turned down to the minimum to keep the comparison with a non-reasoning model fair.
- **Reproducibility and cost.** Every LLM response is cached in SQLite, keyed on (model, system prompt, prompt,
  temperature), and sentence embeddings are cached per KG node. Interrupted runs resume, and re-evaluation is free.
  A thread pool with a requests-per-minute limiter and exponential back-off handles API quotas.
- **Safety.** The vector index is rebuilt from the CSV instead of unpickling the repository's `.pickle` file.
- **Tests.** `pytest` covers the triple parser, JSON structuring, prompt construction, entity-response parsing, both
  evaluators, the confidence intervals, the pair-level test and the option-count baseline. The tests need no network or GPU.
  GitHub Actions runs them on Python 3.10 and 3.12, and checks that the committed metrics still follow from the saved
  model outputs.

## Repository layout

```
kg_rag/pipeline/            ← this project's code
  retrieval.py              entity extraction, node matching, prompt-aware pruning
  kg_parse.py               KG sentence → typed triple parser
  strategies.py             modes 0–8 context builders
  llm.py                    Gemini client: cache, rate limit, retries
  evaluate.py               strict + robust accuracy, Wilson CI, McNemar, pair-level test
  baseline.py               option-count baseline and retrieval-ceiling breakdown (no API key)
  run_mcq.py                CLI runner
kg_rag/rag_based_generation/GPT/run_mcq_qa.py   assignment entry point (delegates to the pipeline)
scripts/retrieval_diagnostics.py                offline retrieval-recall analysis (no API key)
scripts/make_report.py                          figure + PDF report from the metrics
data/assignment_results/                        model outputs (*.csv), metrics.json, results_table.md
report/                                         report.pdf
tests/                                          unit tests
```

The rest of the tree (`kg_rag/utility.py`, notebooks, `data/results`) is the original KG-RAG code, kept for
reference.

## Reproduce

```powershell
python -m venv .venv
.\.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements-pipeline.txt
copy .env.example .env            # then paste GOOGLE_API_KEY from https://aistudio.google.com/app/apikey

python -m pytest -q tests                                  # unit tests
python scripts/retrieval_diagnostics.py                    # offline retrieval analysis
python -m kg_rag.pipeline.run_mcq --modes 0 1 2 3 4        # or: bash run_gemini.sh
python data/assignment_results/evaluate_gemini.py          # metrics table
python -m kg_rag.pipeline.baseline                         # option-count baseline (offline)
python scripts/make_report.py                              # figure + report/report.pdf
```

Useful flags: `--model gemini-3.5-flash` (paid key), `--limit 20` (smoke test), `--gold-entities` (skip LLM entity
extraction, as an ablation), and `--free-tier`. A full run is about 1,840 Gemini calls. With `--free-tier` the runner
paces requests, and when the daily quota runs out it stops cleanly; rerun the same command the next day and it
resumes from the cache. The required modes 0–3 are scheduled before the extra mode 4.

## Citation

```
Soman K. et al. (2024). Biomedical knowledge graph-optimized prompt generation for large language models.
Bioinformatics 40(9). arXiv:2311.17330
```

Original KG-RAG code: [BaranziniLab/KG_RAG](https://github.com/BaranziniLab/KG_RAG) (Apache-2.0). Assignment starter
repository: [C-anwoy/LLM2401-Assignment](https://github.com/C-anwoy/LLM2401-Assignment).
