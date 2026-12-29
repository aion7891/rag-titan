"""
B3: is the golden judge right? Run on demand, with real models.

    python tools/benchmarks/b1_run.py --size 150 --catalogs 30 --out .rag_titan_eval/b1
    python tools/benchmarks/b3_run.py --golden .rag_titan_eval/b1/golden.json
    python tools/benchmarks/b3_run.py --golden ... --reviewer-provider anthropic   # a cloud B

Takes a B1 golden set (its corpus options are read from golden.b1.json next to it), keeps the
records b1_score finds right, adds copies with one planted error each (b3_mutate.py), and
runs judge_golden() on all of them with the brief BRIEF. Clean records must pass; planted ones
must not. Writes golden.b3.json in --out with every verdict and the numbers. Replies are cached
in --out/workspace, so a rerun with the same options costs no model calls.
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))    # tools/ is not a package
from b1_corpus import build_corpus  # noqa: E402
from b3_mutate import BRIEF, b3_records  # noqa: E402
from b3_score import report_lines, score_b3  # noqa: E402

ROLES = ("judge", "reviewer", "adjudicator")
CORPUS = {"sheets": 120, "seed": 7, "catalogs": 30, "people": 0}


def options(argv=None):
    parser = argparse.ArgumentParser(description="B3: the golden judge on planted errors")
    parser.add_argument("--golden", required=True, help="a B1 golden set (b1_run.py output)")
    for name in CORPUS:
        parser.add_argument(f"--{name}", type=int,
                            help=f"corpus option of the B1 run (default: from its .b1.json, "
                                 f"else {CORPUS[name]})")
    parser.add_argument("--clean", type=int, default=75, help="clean records")
    parser.add_argument("--per-kind", type=int, default=9, help="planted records of each kind")
    parser.add_argument("--pick-seed", type=int, default=3, help="which records are picked")
    for role in ROLES:
        parser.add_argument(f"--{role}-provider")
        parser.add_argument(f"--{role}-model")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-calls", type=int, default=None)
    parser.add_argument("--out", default=".rag_titan_eval/b3", help="folder for all outputs")
    return parser.parse_args(argv)


def corpus_options(args):
    """The B1 run's corpus options: the flags, else its golden.b1.json, else CORPUS."""
    golden = Path(args.golden)
    report = golden.with_name(f"{golden.stem}.b1.json")
    stored = json.loads(report.read_text(encoding="utf-8")).get("options", {}) \
        if report.is_file() else {}
    return {name: getattr(args, name) if getattr(args, name) is not None
            else stored.get(name, default) for name, default in CORPUS.items()}


def run_b3(args, models):
    """
    Judge the B3 records; return the report (also written to --out/golden.b3.json).

    Args:
        args: the options().
        models: {"judge", "reviewer", "adjudicator"} chat models.
    """
    from rag_titan.evaluation.judge import judge_golden

    corpus = corpus_options(args)
    documents, facts = build_corpus(corpus["sheets"], corpus["seed"], corpus["catalogs"],
                                    corpus["people"])
    golden = json.loads(Path(args.golden).read_text(encoding="utf-8"))
    records, truth = b3_records(golden, documents, facts, clean=args.clean,
                                per_kind=args.per_kind, seed=args.pick_seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    result = judge_golden(records, documents=documents, brief=BRIEF, workspace=out / "workspace",
                          workers=args.workers, max_calls=args.max_calls, **models)
    seconds = round(time.time() - started)
    if result["summary"]["stopped"]:
        raise SystemExit(f"B3 stopped: {result['summary']['stopped']}")
    numbers = score_b3(result["records"], truth)
    report = {"options": {**vars(args), **corpus}, "seconds": seconds,
              "models": result["summary"]["models"], "summary": result["summary"],
              "numbers": {key: value for key, value in numbers.items() if key != "rows"},
              "rows": numbers["rows"], "records": result["records"], "truth": truth}
    path = out / "golden.b3.json"
    path.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    about = f"{', '.join(f'{r} {m}' for r, m in report['models'].items())}; " \
            f"{len(records)} records; {seconds / max(len(records), 1):.1f} s a record"
    print("\n".join(report_lines(numbers, about)))
    print(f"Report: {path}")
    return report


def main():
    from rag_titan import get_settings
    from rag_titan.evaluation.judge.models import role_models

    args = options()
    choices = {role: (getattr(args, f"{role}_provider"), getattr(args, f"{role}_model"))
               for role in ROLES}
    run_b3(args, role_models(get_settings(), choices))


if __name__ == "__main__":
    main()
