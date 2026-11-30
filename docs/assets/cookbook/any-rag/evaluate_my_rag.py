"""
Evaluate my_rag.py with rag-titan: one call, no data file to build.

    python evaluate_my_rag.py --top-k 3 --output top3.json

evaluate_any() asks every golden question, finds the returned passages in the documents,
scores every stage the RAG shows, and adds the analysis (error ranges, failure codes,
the weakest areas).
"""

import argparse

from my_rag import answer

from rag_titan.evaluation import ReportManager, evaluate_any

parser = argparse.ArgumentParser(description="evaluate the stand-in RAG")
parser.add_argument("--top-k", type=int, default=3, help="passages my_rag retrieves")
parser.add_argument("--output", default="report.json", help="where to save the report")
arguments = parser.parse_args()

report = evaluate_any(lambda question: answer(question, top_k=arguments.top_k),
                      "golden.json", files=["documents"], k=3)
ReportManager().save_json(report, arguments.output)
print(f"\nReport saved: {arguments.output}")
