"""
B1: are the labels of generated golden questions right? Run on demand, with real models.

    python tools/benchmarks/b1_run.py --size 40 --generator gemma3:4b --verifier qwen3:4b
    python tools/benchmarks/b1_run.py --size 150 --catalogs 30     # with copied facts (check 4)

Builds the planted corpus (tools/benchmarks/b1_corpus.py), runs generate_golden() on it with
two local Ollama models, scores every accepted and review question against the fact table by
code, and writes golden.b1.json next to the golden set. Replies are cached in the workspace,
so a rerun with the same options costs no model calls. Targets (design 2.6, B1): answer
precision 97% or more, evidence precision 99% or more, unanswerable validity 98% or more;
with --catalogs, alternative recall 90% or more and no conflict accepted.
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))    # tools/ is not a package
from b1_alternatives import score_alternatives  # noqa: E402
from b1_corpus import build_corpus  # noqa: E402
from b1_score import score_records  # noqa: E402

TARGETS = {"answer_precision": 0.97, "evidence_precision": 0.99, "unanswerable_valid": 0.98}


def options():
    parser = argparse.ArgumentParser(description="B1 planted-corpus benchmark")
    parser.add_argument("--size", type=int, default=40, help="questions to ask for")
    parser.add_argument("--sheets", type=int, default=120, help="product sheets in the corpus")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--catalogs", type=int, default=0,
                        help="catalog pages that copy facts (half changed): tests check 4")
    parser.add_argument("--generator", default="gemma3:4b")
    parser.add_argument("--verifier", default="qwen3:4b")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-calls", type=int, default=None)
    parser.add_argument("--out", default=".rag_titan_eval/b1", help="folder for all outputs")
    return parser.parse_args()


def percent(pair):
    right, total = pair
    return f"{right}/{total} = {right / total:.1%}" if total else "0/0"


def report_lines(scores, quality, seconds):
    """The lines printed at the end: the B1 numbers, the yield and the records to look at."""
    numbers = scores["accept"]["numbers"]
    lines = ["B1 on the planted corpus (accepted questions)"]
    for key in ("answer_precision", "evidence_precision", "unanswerable_valid"):
        right, total = numbers[key]
        met = "" if not total else (" ok" if right / total >= TARGETS[key] else " BELOW TARGET")
        lines.append(f"  {key}: {percent(numbers[key])} (target {TARGETS[key]:.0%}){met}")
    lines.append(f"  names its product: {percent(numbers['names_product'])}")
    lines.append(f"  unanswerable to check by hand: {numbers['unanswerable_to_check']}")
    review = scores["review"]["numbers"]
    lines.append(f"Review questions: answer {percent(review['answer_precision'])}, "
                 f"evidence {percent(review['evidence_precision'])}")
    lines.append(f"Yield {quality['yield']:.0%}: accept {quality['accept']}, review "
                 f"{quality['review']}, drop {quality['drop']}, surplus {quality['surplus']}")
    lines.append(f"  types: {quality['types']}  short: {quality['short']}")
    lines.append(f"  dropped because: {quality['drop_reasons']}")
    lines.append(f"  calls: {quality['calls']}  time: {seconds / 60:.1f} min")
    if scores.get("alternatives"):
        found = scores["alternatives"]
        lines.append(f"Check 4 on {found['records']} records with copies: alternative recall "
                     f"{percent(found['alternative_recall'])} (target 90%), precision "
                     f"{percent(found['alternative_precision'])}; conflict recall "
                     f"{percent(found['conflict_recall'])}, precision "
                     f"{percent(found['conflict_precision'])}; conflicts accepted "
                     f"{found['conflicts_accepted']} (target 0)")
    wrong = [row for row in scores["accept"]["rows"] if row.get("answer_ok") is False
             or row.get("evidence_ok") is False or ("valid" in row and row["valid"] is not True)]
    lines += [f"  look at {row['id']} ({row['task_type']}): {row['question']} -> "
              f"{ {k: v for k, v in row.items() if k not in ('id', 'question', 'task_type')} }"
              for row in wrong]
    return lines


def main():
    from rag_titan.evaluation import generate_golden
    from rag_titan.llm import OllamaLLM

    args = options()
    out = Path(args.out)
    documents, truth = build_corpus(args.sheets, args.seed, args.catalogs)
    started = time.time()
    result = generate_golden(documents=documents, size=args.size,
                             llm=OllamaLLM(args.generator), verifier=OllamaLLM(args.verifier),
                             output=out / "golden.json", workspace=out / "workspace",
                             seed=args.seed, workers=args.workers, max_calls=args.max_calls,
                             show=True)
    seconds = time.time() - started
    scores = {"accept": score_records(result["questions"], documents, truth),
              "review": score_records(result["review"], documents, truth)}
    if args.catalogs:
        scores["alternatives"] = score_alternatives(
            [(r, "accept") for r in result["questions"]] +
            [(r, "review") for r in result["review"]], truth)
    report = {"options": vars(args), "seconds": round(seconds), "quality": result["quality"],
              "scores": scores, "golden": result["path"]}
    golden = Path(result["path"])
    path = golden.with_name(f"{golden.stem}.b1.json")        # golden-v2.json -> golden-v2.b1.json
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\n".join(report_lines(scores, result["quality"], seconds)))
    print(f"Report: {path}")


if __name__ == "__main__":
    main()
