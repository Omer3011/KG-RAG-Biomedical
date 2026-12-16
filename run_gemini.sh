#!/bin/bash
# Reproduce KG-RAG (mode 0), run the three improvement strategies (modes 1-3)
# and the extra option-aware variant (mode 4).
#   bash run_gemini.sh                         # paid key
#   bash run_gemini.sh gemini-3.5-flash-lite --free-tier   # free key: paced, resumable
MODEL=${1:-gemini-3.5-flash-lite}
python -m kg_rag.rag_based_generation.GPT.run_mcq_qa "$MODEL" 0 1 2 3 4 "${@:2}"
