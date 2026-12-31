# KG-RAG++: Structuring and Enriching Knowledge-Graph Context for Biomedical QA
_ELL881/AIL821 Assignment · Reproduction and extension of KG-RAG (Soman et al., 2024) with {{model}}_

## 1. Introduction

LLMs answer biomedical questions fluently but unreliably. KG-RAG (Soman et al., 2024) grounds them in SPOKE, a
biomedical knowledge graph (KG) of 27M nodes and 53M edges. It extracts the disease entities in a question, matches
them to SPOKE disease nodes, and keeps only the node facts that are semantically closest to the question
("prompt-aware context"). This assignment asks us to (i) reproduce KG-RAG with Gemini on the BiomixQA multiple-choice
set (306 questions: *which gene (256) or variant (50) from a list of five is associated with disease A and disease B?*) and (ii) test three
context post-processing strategies. We also locate the main error source, which is retrieval rather than
presentation, and test a fourth variant that targets it.

## 2. Method

**KG-RAG baseline (mode 0).** (1) Gemini extracts disease names as JSON. (2) Each name is matched to its nearest
SPOKE disease node by MiniLM cosine similarity. (3) That node's facts are taken as sentences, e.g. *"Disease psoriasis
associates Gene HLA-B"*. (4) Facts are ranked by PubMedBERT similarity to
the question. A fact is kept if it is above the 75th percentile **and** above 0.5, with at most 150 facts split
across the entities. (5) Gemini answers from `Context: … Question: …` in JSON.

**Strategy I: structured context (mode 1).** We invert step 3. A parser anchored on SPOKE's closed vocabularies of
node types and predicates recovers typed triples, including multi-word names such as *Cornelia de Lange syndrome*.
It covers 99.3% of 110k sampled KG sentences, and the remaining ontology-ID sentences are handled separately. Triples
are regrouped as `Diseases → <disease> → {Genetic Associations, Variant Associations, Symptoms, Resembles, Is A, …} →
[{Gene, Provenance[]}]`, and duplicate facts are merged by unioning their provenance (the provided CSV carries no
provenance, so these lists are empty and only add length). Facts that do not parse are
kept verbatim, so the structured context loses nothing.

**Strategy II: prior-knowledge suffix (mode 2).** The natural-language context is followed by explicit priors. The
two from the assignment are *"Provenance & Symptoms information is useless"* and *"Similar diseases tend to have
similar gene associations"*. We add two task priors that state the MCQ contract: the answer is the single listed gene
linked to both diseases, and it must be copied exactly from the list.

**Strategy III: aggregation (mode 3).** The JSON context of I followed by the priors of II.

**Extra: option-aware retrieval (mode 4).** Strategies I–III only change *presentation*, so they cannot help when
the answer gene was pruned away in step 4. Pruning ranks facts by similarity to the whole question, and every
*"Disease X associates Gene Y"* fact looks almost the same to a sentence encoder. Mode 4 therefore adds, for each
matched node, every fact that mentions one of the five options. The options are part of the prompt, so this is still
prompt-aware retrieval and uses no labels. It is then formatted as in mode 3.

**Controlled comparison.** Retrieval (steps 1–4) runs once per question and is shared by all modes, so differences
between modes 0–3 come only from presentation.

## 3. Implementation

The starter code pins 2023-era LangChain/Chroma/OpenAI packages that do not install on current Python, so we ported
the pipeline to a small tested package (`kg_rag/pipeline`, with unit tests). The port uses the same embedding models,
thresholds and ranking. Chroma is replaced by an equivalent in-memory cosine search; the embeddings are unit-norm, so
L2 and cosine give the same ranking. The vector index is built from the CSV, so the repository's pickle file is never
loaded. Every Gemini response is cached in SQLite and every node's sentence embeddings are cached on disk. A paced,
retrying client stops cleanly when the daily free-tier quota runs out, and the next run resumes from the cache.

We fixed four issues in the starter code:

- `temperature` was accepted but never sent to Gemini. We now decode at temperature 0.
- `gemini-1.5-flash` has been retired and the 2.5 models are closed to new API keys. We use **{{model}}** with
  `thinking_level=minimal`, which produced no reasoning tokens. Like the original, it is a small, fast,
  non-reasoning model. The free tier allows only 20 requests a day for gemini-3.5-flash, which is too few for the
  ≈1,840 calls this study needs, so we used the lite model. All modes use the same model.
- The provided evaluator scores any reply that is not strict JSON as wrong. We report its score ("official") next to
  a format-robust score that takes the answer from JSON, an `answer:` field, or a single option named in the text.
- Entity-extraction failures crashed the question. They now fall back to KG-RAG's own question-level node search.

## 4. Experiments

All 306 BiomixQA MCQs are used. We report accuracy with 95% Wilson intervals and an exact McNemar test against
mode 0 on the same questions. The 306 questions cover only 144 distinct disease pairs, because most pairs are asked in
both orders, so questions are not independent. We therefore also report an exact sign-flip test on score differences
summed within each pair (*pair-level p*), and base our conclusions on it. *Answer in context* is the share of prompts whose context mentions the gold gene at
all, i.e. retrieval recall.

[[FIGURE]]

{{table}}

**Reproduction.** KG-RAG with {{model}} scores **{{acc0}}%**. All 1,530 replies were valid JSON, so the official
and format-robust metrics agree exactly, and no API call failed.

**A baseline with no answer LLM.** For each question we pick the option mentioned by the most matched disease nodes,
splitting ties evenly. Gemini is used only to extract the disease names. This scores **{{count_acc}}%**, above modes 0, 1 and 3.
Modes 2 and 4 are ahead of it by only {{count_delta2}} and {{count_delta4}} points (pair-level p = {{count_p2}} and {{count_p4}}), so no
mode is significantly better than counting. The baseline sees more evidence than modes 0–3: like mode 4 it looks
the options up in the full, unpruned facts of each node. It shows that this benchmark mostly measures whether the right facts
were retrieved, not how well the LLM reasons over them.

**Where the errors are.** Retrieval decides almost everything. In 264 of 306 questions (86.3%) the pruned context
contains the gold gene, and there every mode scores 95.5–97.1%. In the remaining 42 questions the
answer is missing: 12 lost it to pruning, and in 30 it was in none of the matched nodes. They hold most of the errors, and the modes differ mainly in how they handle them:

| Mode | Acc. when answer in context | Acc. when answer missing | "None"-type replies | Mean prompt (chars) |
|---|---|---|---|---|
| 0 KG-RAG | 96.2% (n=264) | 16.7% (n=42) | 21 | 4,731 |
| 1 JSON | 95.5% (n=264) | 4.8% (n=42) | 33 | 6,788 |
| 2 Prior | 96.2% (n=264) | 50.0% (n=42) | 2 | 5,271 |
| 3 JSON + prior | 96.6% (n=264) | 31.0% (n=42) | 1 | 7,328 |
| 4 Option-aware | 97.1% (n=276) | 16.7% (n=30) | 1 | 7,350 |

**Strategy I (JSON) scores slightly lower** ({{delta1}} points, pair-level p = {{pair_p1}}, not significant). It is 43% longer and does not help when the
evidence is present. When the evidence is missing, the explicit structure makes the absence obvious and the model
abstains ("None") more often, which always scores as wrong: 10 questions flip from right to wrong and 3 the other way.

**Strategy II (prior knowledge) is the only significant gain among the three required strategies** ({{delta2}} points,
pair-level p = {{pair_p2}}). It does not change
accuracy when the evidence is present. Its effect is on the 42 missing-evidence questions, where accuracy goes from
16.7% to 50.0%. The task prior ("exactly one option is correct, never answer None") stops the model abstaining
(21 → 2 "None" replies). With abstention blocked, the model must commit to an option, using its own memory or the
remaining context (a forced guess alone would give 20%). As a result, Strategy II scores above the 86.3% retrieval
recall. We did not ablate the task and domain priors separately, so the gain cannot be credited to biomedical knowledge: it
may come entirely from the instruction to always pick an option.

**Strategy III (aggregation)** scores {{acc3}}% ({{delta3}}, pair-level p = {{pair_p3}}). The priors recover most of what JSON
loses, but the combination is no better than the priors alone (question-level p = 0.12 vs mode 2).

**Option-aware retrieval** raises retrieval recall from 86.3% to 90.2%, the most the matched nodes allow. It scores
{{acc4}}% ({{delta4}}, pair-level p = {{pair_p4}}), 6 wins and 1 loss against mode 3 (question-level p = 0.125, not significant) on the same JSON + prior format, and its
in-context accuracy (97.1%) is the highest of all modes. It fixes pruning errors at the source, but cannot
help the 30 questions whose answer is in none of the matched nodes.

**What sets the 90.2% ceiling.** Mostly the KG extract, not node matching. In 16 of those 30 questions both diseases were
matched to exactly the right node, and the provided CSV simply does not link the answer to either one. In the other 14,
at least one disease has no node under its benchmark name, and some of those names are malformed
(`keratinocyte carcinoma"@e`). Better matching could plausibly recover 6 of the 14, by mapping *keratinocyte carcinoma* to
its subtypes *basal cell carcinoma* and *squamous cell carcinoma*, whose nodes do contain the answer.

**Caveats.** The test set is one benchmark of 306 questions, run once at temperature 0. Only the Strategy II and
option-aware gains over mode 0 are significant at α = 0.05, and the option-aware one only narrowly at pair level. The
Wilson intervals treat questions as independent, so they are somewhat too narrow. The priors ask for a "gene" even on
the 50 variant questions. The flash-lite model may react to formatting differently from the
original gemini-1.5-flash.

## 5. Conclusion

We reproduced KG-RAG on BiomixQA ({{acc0}}%) and evaluated the three required strategies on identical retrieved
facts. Presentation matters less than expected. JSON structuring does not help. A short prior-knowledge suffix that
states the task contract and one domain heuristic is the most effective change: {{delta2}} points, pair-level p = {{pair_p2}}. Most
remaining errors are retrieval errors: with the answer in context, every mode exceeds 95%. No mode significantly beats
simply counting which option the matched diseases mention ({{count_acc}}%). Targeting retrieval
directly with option-aware fact selection gives a comparable gain over the baseline (pair-level p = {{pair_p4}}), though not significantly above mode 3. The natural next step is to combine
option-aware retrieval with the natural-language context and priors of mode 2, and to ablate the priors. Raising the 90.2%
recall ceiling mainly needs a more complete KG extract, with disease-name aliases as a smaller gain.

## References

- Soman K. et al. (2024). Biomedical knowledge graph-optimized prompt generation for large language models.
  *Bioinformatics* 40(9), btae560. arXiv:2311.17330.
- Morris J. H. et al. (2023). The scalable precision medicine open knowledge engine (SPOKE). *Bioinformatics* 39(2).
- Code: github.com/BaranziniLab/KG_RAG (Apache-2.0); assignment starter: github.com/C-anwoy/LLM2401-Assignment.
