"""KG-RAG++: a lightweight, reproducible re-implementation of KG-RAG
(Soman et al., 2024) for the BiomixQA MCQ benchmark, plus three
context post-processing strategies:

    mode 0  KG-RAG baseline            (natural-language KG context)
    mode 1  Structured / JSON context  (Strategy I)
    mode 2  Prior-knowledge suffix     (Strategy II)
    mode 3  JSON + prior knowledge     (Strategy III, aggregation of 1 & 2)
    mode 4  Option-aware retrieval + mode 3   (extra, beyond the assignment)

Follow-up experiment (which part of the mode 2 suffix helps?):

    mode 5  Mode 0 + only the "always pick an option" instruction
    mode 6  Mode 0 + only the other hints of the suffix
    mode 7  Option-aware retrieval + mode 2   (natural-language context)
    mode 8  No context: the question alone
"""

MODES = {
    0: "kg_rag",
    1: "kg_rag_json",
    2: "kg_rag_prior",
    3: "kg_rag_json_prior",
    4: "kg_rag_option_aware",
    5: "kg_rag_forced_choice",
    6: "kg_rag_hints",
    7: "kg_rag_option_aware_text",
    8: "no_context",
}
OPTION_AWARE_MODES = {4, 7}
NO_CONTEXT_MODE = 8
