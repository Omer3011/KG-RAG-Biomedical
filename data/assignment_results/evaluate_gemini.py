"""Evaluate every <model>_kg_rag_based_mcq_<mode>.csv in this folder.

Reports the assignment's original (strict JSON) accuracy alongside a robust
accuracy, 95% CIs and McNemar tests vs. the KG-RAG baseline.

    python data/assignment_results/evaluate_gemini.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from kg_rag.pipeline.evaluate import main  # noqa: E402

if __name__ == "__main__":
    main([str(Path(__file__).resolve().parent)] + sys.argv[1:])
