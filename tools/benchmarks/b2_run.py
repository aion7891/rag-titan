"""
B2: does the checker agree with human labels? Run on demand, with a real model.

    python tools/benchmarks/b2_run.py --size 100 --verifier qwen3:4b

Downloads SQuAD 2.0 dev once (tools/benchmarks/b2_squad.py), turns 100 of its questions into
golden records plus corrupted copies, runs the verification cascade on every one (closed book
kept: Wikipedia questions are often known by heart, which is not what B2 measures), and writes
b2.json with one row per record and the numbers of b2_score.py. Replies are cached.
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))    # tools/ is not a package
from b2_score import b2_numbers  # noqa: E402
from b2_squad import build_b2, download, load_squad  # noqa: E402


def options():
    parser = argparse.ArgumentParser(description="B2 human-label agreement benchmark")
    parser.add_argument("--size", type=int, default=100, help="human records")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--verifier", default="qwen3:4b")
    parser.add_argument("--max-calls", type=int, default=None)
    parser.add_argument("--out", default=".rag_titan_eval/b2", help="folder for all outputs")
    return parser.parse_args()


def check_all(records, verifier, index):
    """One row per record; stops cleanly when the model stops answering or the limit is hit."""
    from rag_titan.evaluation.runtime import BudgetExhausted, ModelReplyError, ModelUnavailable
    from rag_titan.evaluation.verify import compare, verify_question
    from rag_titan.evaluation.verify.prompts import CANNOT
    rows, stopped = [], None
    for record in records:
        try:
            result = verify_question(record, verifier, index, same_model=False,
                                     keep_parametric=True)
        except (BudgetExhausted, ModelUnavailable) as error:
            stopped = str(error)
            break
        except ModelReplyError as error:
            result = {"decision": "drop", "confidence": 0.0, "tags": [], "round_trip": "",
                      "dropped_because": f"model reply: {error}"}
        trip = result["round_trip"] or ""
        rows.append({"id": record["id"], "human": "corruption" not in record,
                     "corruption": record.get("corruption"), "decision": result["decision"],
                     "confidence": result["confidence"], "tags": result["tags"],
                     "dropped_because": result["dropped_because"], "round_trip": trip,
                     "facts_agree": CANNOT not in trip.upper()
                     and compare(trip, record)["coverage"] == 1})
    return rows, stopped


def report_lines(numbers, stopped, seconds, calls):
    def show(name):
        right, total = numbers[name]
        return f"{right}/{total} = {right / total:.1%}" if total else "0/0"
    lines = ["B2 on SQuAD 2.0 dev",
             f"  human accepted: {show('human_accepted')} (target 90%); kept for review or "
             f"accepted: {show('human_kept')}",
             f"  corrupted rejected: {show('corrupted_rejected')} (target 95%); dropped: "
             f"{show('corrupted_dropped')}",
             f"  by corruption: {numbers['by_corruption']}",
             f"  facts only, without the F1 floor: human agree {show('human_facts_agree')}, "
             f"corrupted agree {show('corrupted_facts_agree')}",
             f"  human answered without the paragraph (parametric): {show('human_parametric')}",
             "  calibration: " + ", ".join(f"{band['band']}: {band['right']}/{band['records']} "
                                         "right" for band in numbers["calibration"]),
             f"  calls: {calls}  time: {seconds / 60:.1f} min"]
    return lines + ([f"  STOPPED: {stopped}"] if stopped else [])


def main():
    from rag_titan.evaluation.generate.passages import split_passages
    from rag_titan.evaluation.runtime import CachedLLM
    from rag_titan.evaluation.verify import PassageIndex
    from rag_titan.llm import OllamaLLM

    args, started = options(), time.time()
    out = Path(args.out)
    documents, human, corrupted = build_b2(load_squad(download(out)), args.size, args.seed)
    index = PassageIndex([p for name, text in documents.items()
                          for p in split_passages(name, text)])
    verifier = CachedLLM(OllamaLLM(args.verifier), out / "cache.sqlite", args.max_calls)
    rows, stopped = check_all(human + corrupted, verifier, index)
    numbers = b2_numbers(rows)
    seconds = time.time() - started
    calls = verifier.stats()
    path = out / "b2.json"
    path.write_text(json.dumps({"options": vars(args), "seconds": round(seconds),
                                "numbers": numbers, "stopped": stopped, "calls": calls,
                                "rows": rows}, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    print("\n".join(report_lines(numbers, stopped, seconds, calls)))
    print(f"Report: {path}")


if __name__ == "__main__":
    main()
