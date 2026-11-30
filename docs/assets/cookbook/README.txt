rag-titan evaluation cookbook

Teaching data: fictional company policies, hand-written answers and toy vectors.
Scores are computed by the real package, not by an LLM judge.

Install: python -m pip install "rag-titan==0.16.0"
Run: rag-titan evaluate --input sample.json --output baseline.json --k 3
Inspect: python inspect_report.py baseline.json
Compare: rag-titan evaluate --input missed-evidence.json --output candidate.json --baseline baseline.json --k 3 --fail-on-regression
The comparison intentionally exits with code 1.

Optional live recipe: pull gemma3:4b and nomic-embed-text in Ollama, then run
python live_evaluation.py. It uses real models; scores and timings vary.

your-rag/: the complete guide, step by step, on a tiny stand-in RAG (no model
needed). Its expected/ folder holds the real output of every command.
weakness-map/: read where a RAG fails (which kind of question, which stage), on a
stand-in RAG with a planted fault. Its expected/ folder holds the real output.
any-rag/: evaluate your own RAG with one call (evaluate_any), compare two setups,
and score a log file. Its expected/ folder holds the real output.
Guide: https://aion7891.github.io/rag-titan/cookbook/
