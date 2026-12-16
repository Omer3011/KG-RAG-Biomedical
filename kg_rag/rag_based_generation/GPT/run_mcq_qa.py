'''
Assignment entry point (kept with the original CLI):

    python -m kg_rag.rag_based_generation.GPT.run_mcq_qa <gemini-model-id> [MODE ...]

### MODE 0: Original KG_RAG                     ###
### MODE 1: jsonlize the context from KG search ###
### MODE 2: Add the prior domain knowledge      ###
### MODE 3: Combine MODE 1 & 2                  ###
### MODE 4: Option-aware retrieval + MODE 3 (extra) ###

The implementation lives in kg_rag/pipeline (see README.md). Retrieval is done
once per question and shared by all requested modes, so the strategies are
compared on identical KG facts. Outputs are written to SAVE_RESULTS_PATH as
<model>_kg_rag_based_mcq_<MODE>.csv, the format expected by
data/assignment_results/evaluate_gemini.py.
'''
import sys

from kg_rag.pipeline.run_mcq import main

if __name__ == "__main__":
    model = sys.argv[1] if len(sys.argv) > 1 else None
    modes = [a for a in sys.argv[2:] if a.isdigit()] or ["0", "1", "2", "3"]
    flags = [a for a in sys.argv[2:] if not a.isdigit()]  # e.g. --free-tier
    main((["--model", model] if model else []) + ["--modes", *modes] + flags)
