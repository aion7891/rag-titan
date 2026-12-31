"""
`rag-titan golden score FILE`: is the golden set good enough to trust a score made with it?

    rag-titan golden score golden.json
    rag-titan golden score golden.json --files docs/ --brief golden-brief.md
    rag-titan golden score golden.json --weights V=2,R=2 --json

Told by code, with no model: five parts (C capabilities, S scenarios, V trusted, E evidence,
R risks), their weighted mean, stage readiness, warnings and what to add. --files also checks
that the evidence quotes are still in the documents; --brief adds R. See
evaluation/golden_score/. `rag-titan golden --size N` and `golden judge` end with score_line().
"""

import json

from rag_titan.evaluation.brief import load_brief
from rag_titan.evaluation.generate.fingerprints import read_documents
from rag_titan.evaluation.golden_score import golden_score

NOT_WITH_SCORE = (("--questions", "questions"), ("--size", "size"), ("--verify", "verify"),
                  ("--mix", "mix"), ("--styles", "styles"), ("--judge", "judge"))


def add_score_options(golden):
    """Describe the options of `rag-titan golden score`."""
    golden.add_argument("--weights", help="with `golden score`: the weights of the parts, e.g. "
                                          "V=2,R=2 (default: all 1)")
    golden.add_argument("--json", action="store_true",
                        help="with `golden score`: print the report as JSON")


def check_score_options(args):
    """Stop with a clear message when --weights or --json is given without `golden score`."""
    if args.action != "score" and (args.weights or args.json):
        raise SystemExit("rag-titan golden: --weights and --json go with "
                         "rag-titan golden score FILE")


def run_score(args):
    """Print the score report of the golden file (text, or JSON with --json)."""
    if not args.file:
        raise SystemExit("rag-titan golden score: give the golden file, for example "
                         "rag-titan golden score golden.json --files docs/")
    others = [name for name, key in NOT_WITH_SCORE if getattr(args, key, None)]
    if others:
        raise SystemExit(f"rag-titan golden score: drop {', '.join(others)}: the score reads "
                         "a golden file")
    try:
        documents = read_documents(args.files) if args.files else None
        report = golden_score(args.file, documents=documents, brief=load_brief(args.brief),
                              weights=args.weights)
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"rag-titan golden score: {error}")
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return
    print("\n".join(report_lines(report, args.file)))


def report_lines(report, path):
    """
    The score report as lines of text.

    Args:
        report: golden_score()'s result.
        path: the golden file, for the title.
    """
    lines = [f"Golden set score: {_score(report['score'])}/100   {path}, "
             f"{report['questions']} questions", "  part             score  weight  detail"]
    for letter, part in report["parts"].items():
        score = _percent(part["score"])
        lines.append(f"  {letter} {part['name']:<14} {score:>5}  {part['weight']:>6g}  "
                     f"{part['detail']}")
    lines.append("Stage readiness")
    lines += [f"  {row['stage']:<13} {row['status']:<8} {row['note']}"
              for row in report["readiness"]]
    if report["warnings"]:
        lines.append("Warnings")
        lines += [f"  {line}" for line in report["warnings"]]
    if report["advice"]:
        lines.append("To raise it")
        lines += [f"  - {line}" for line in report["advice"]]
    return lines


def score_line(path, files=None, brief=None):
    """
    One line with the score of a golden file just written or judged, or "" when it has none
    (an empty set, or a file that cannot be read).

    Args:
        path: the golden file.
        files: the documents, to check the quotes.
        brief: the brief file or None.
    """
    try:
        documents = read_documents(files) if files else None
        report = golden_score(path, documents=documents, brief=load_brief(brief))
    except (FileNotFoundError, ValueError):
        return ""
    parts = " · ".join(f"{letter} {_percent(part['score'])}"
                       for letter, part in report["parts"].items())
    command = f"rag-titan golden score {path}" + (f" --files {' '.join(files)}" if files else "") \
        + (f" --brief {brief}" if brief else "")
    return f"Golden set score: {_score(report['score'])}/100 ({parts}). Details: {command}"


def _score(value):
    """A score from 0 to 100 as a whole number, or n/a."""
    return "n/a" if value is None else str(round(value))


def _percent(value):
    """A part's score from 0 to 1 as a whole number from 0 to 100, or n/a."""
    return "n/a" if value is None else str(round(100 * value))

