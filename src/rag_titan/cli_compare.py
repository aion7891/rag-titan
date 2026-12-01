"""
`rag-titan compare`: is the second setup better than the first, or is it noise?

    rag-titan compare dense.json hybrid.json --names dense hybrid
    rag-titan compare dense.json hybrid.json --output comparison.json

Both reports must come from the same golden questions (saved by `rag-titan evaluate`).
Each metric is compared question by question; see compare_reports().
"""

import json
from pathlib import Path

from rag_titan.evaluation.analysis import compare_reports
from rag_titan.evaluation.reports import ReportManager


def add_compare_command(commands):
    """Describe `rag-titan compare` and its options."""
    compare = commands.add_parser("compare", help="compare two saved evaluation reports")
    compare.add_argument("reports", nargs=2, metavar="REPORT",
                         help="two JSON reports of the same golden questions: first, second")
    compare.add_argument("--names", nargs=2, metavar="NAME",
                         help="what to call the two setups (default: the file names)")
    compare.add_argument("--output", help="also save the comparison as JSON")
    compare.add_argument("--log-level", default="WARNING", help="DEBUG, INFO or WARNING")


def run_compare(args):
    """Print the comparison table, and save it when --output is given."""
    paths = [Path(path) for path in args.reports]
    names = args.names or [path.stem for path in paths]
    if names[0] == names[1]:
        names = [str(paths[0]), str(paths[1])]
    try:
        reports = [ReportManager().load_json(path) for path in paths]
        result = compare_reports(reports[0], reports[1], names=names)
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"rag-titan compare: {error}")
    print(result["summary"])
    if args.output:
        Path(args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"\nComparison saved: {args.output}")
