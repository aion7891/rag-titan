"""
`rag-titan evaluate --runs`: score the logs of any RAG system on golden questions.

    rag-titan evaluate --runs logs.jsonl --golden golden.json --files docs/
    rag-titan evaluate --runs logs.jsonl --golden golden.json --files docs/ \\
        --rename query=question response=answer docs=retrieved

Each line of the log is one question with what the system produced (see
rag_titan/evaluation/adapters/logs.py). --files are the source documents: they are read to
place the returned text and the gold evidence, not indexed.
"""

from pathlib import Path

from rag_titan.cli_evaluate_golden import (
    baseline_lines,
    check_critical_option,
    finish_critical,
    required_level,
)
from rag_titan.evaluation.adapters import evaluate_logs, runs_from_jsonl
from rag_titan.evaluation.adapters.evaluate import shown_text
from rag_titan.evaluation.golden import load_golden
from rag_titan.evaluation.reports import ReportManager


def add_runs_options(evaluate):
    """Describe --runs and --rename of `rag-titan evaluate`."""
    evaluate.add_argument("--runs", help="JSON Lines log of any RAG, one question per line "
                                         "(with --golden; --files are the source documents)")
    evaluate.add_argument("--rename", nargs="+", metavar="FROM=TO",
                          help="map your log's field names, e.g. query=question "
                               "response=answer docs=retrieved")


def rename_map(pairs):
    """Turn ["query=question", ...] into {"query": "question"}, or stop with a clear message."""
    mapping = {}
    for pair in pairs or []:
        source, sign, target = pair.partition("=")
        if not sign or not source or not target:
            raise SystemExit(f"rag-titan evaluate: --rename takes FROM=TO pairs, got {pair!r}")
        mapping[source] = target
    return mapping


def run_evaluate_runs(args):
    """Evaluate a log file, save the JSON and Markdown reports, print the summary."""
    if not args.golden:
        raise SystemExit("rag-titan evaluate: --runs needs --golden")
    if args.input or args.questions or args.retrieval_only:
        raise SystemExit("rag-titan evaluate: --runs cannot be combined with --input, "
                         "--questions or --retrieval-only")
    if args.fail_on_regression and not args.baseline:
        raise SystemExit("rag-titan evaluate: --fail-on-regression needs --baseline")
    try:
        check_critical_option(args, load_golden(args.golden))
        runs = runs_from_jsonl(args.runs, rename_map(args.rename))
        report = evaluate_logs(runs, args.golden, files=args.files, k=args.k,
                               require_validated=required_level(args),
                               baseline=args.baseline, show=False)
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"rag-titan evaluate: {error}")

    manager, path = ReportManager(), Path(args.output)
    manager.save_json(report, path)
    manager.save_markdown(report, path.with_suffix(".md"))
    print(f"Reports saved: {path} and {path.with_suffix('.md')}")
    print(shown_text(report))
    for line in baseline_lines(report):
        print(line)
    finish_critical(args, report)
    if args.fail_on_regression and report.get("regressions"):
        raise SystemExit(1)
