"""
`rag-titan evaluate --golden`: run the pipeline on golden questions and say where it fails.

    rag-titan evaluate --files docs/*.md --golden golden.json
    rag-titan evaluate --files docs/*.md --golden golden.json --rag-type simple iterative
    rag-titan evaluate --files docs/*.md --golden golden.json \\
        --baseline last_report.json --fail-on-regression
    rag-titan evaluate --files docs/*.md --golden golden.json --require-validated auto
    rag-titan evaluate --input data.json --golden golden.json     # your own logged data

With --files the documents are indexed, every golden question is asked, and every stage
is scored (embeddings too). The report gets an "analysis": error ranges, a failure code for
every failed question, the funnel, slices by question type, and the weakest areas.
With --input the golden file only supplies the question metadata for the slices.
--require-validated refuses golden questions checked less than asked: yes (by a person),
batch (or in an audited batch), auto (or accepted by the generator); see evaluation/trust.py.
--fail-on-critical exits with 1 when a question marked critical (rag-titan golden critical)
failed, has no known result or was not asked; see evaluation/critical.py.
"""

import re
from pathlib import Path

from rag_titan.app import RAGTitan
from rag_titan.cli_evaluate_blocks import blocks_lines, with_blocks
from rag_titan.evaluation import RAGEvaluator, analyze, collect_dataset, load_golden
from rag_titan.evaluation.critical import critical_ids, critical_lines, gate_blocks
from rag_titan.evaluation.dataset import check_reviewed
from rag_titan.evaluation.reports import ReportManager
from rag_titan.evaluation.reports.run import add_baseline

# --require-validated word -> require_validated value
LEVELS = {"yes": True, "batch": "batch", "judged": "judged", "auto": "auto"}


def add_golden_option(evaluate):
    """Describe the --golden option of `rag-titan evaluate`."""
    evaluate.add_argument("--golden", help="golden questions JSON file: with --files the "
                                           "pipeline is run on them; with --input it gives the "
                                           "question types and topics for the slices")
    evaluate.add_argument("--require-validated", choices=list(LEVELS),
                          help="with --golden: use only golden questions checked by a person "
                               "(yes), also audited batches (batch), also questions the golden "
                               "judge passed (judged), or also questions the generator "
                               "accepted (auto); default: all, with a note")


def required_level(args):
    """The require_validated value of --require-validated (False when it is not given)."""
    return LEVELS[args.require_validated] if args.require_validated else False


def check_golden_options(args):
    """Stop with a clear message for options that do not go together with --golden."""
    if args.input and args.require_validated:
        raise SystemExit("rag-titan evaluate: --require-validated checks the golden questions "
                         "that are asked; with --input the labels come from your data file")
    if args.input:
        return
    if args.questions:
        raise SystemExit("rag-titan evaluate: give --golden or --questions, not both")
    if args.retrieval_only:
        raise SystemExit("rag-titan evaluate: --golden scores every stage; "
                         "drop --retrieval-only")
    if not args.files:
        raise SystemExit("rag-titan evaluate: --golden needs --files (or --input)")
    if args.fail_on_regression and not args.baseline:
        raise SystemExit("rag-titan evaluate: --fail-on-regression needs --baseline")


def run_evaluate_golden(args, setups):
    """Evaluate every setup on the golden questions, save and print one report each."""
    if args.baseline and len(setups) > 1:
        raise SystemExit("rag-titan evaluate: --baseline compares one setup: "
                         "give one --rag-type, chunker, retriever and reranker")
    try:
        records = check_reviewed(load_golden(args.golden), required_level(args))
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"rag-titan evaluate: {error}")
    check_critical_option(args, records)
    results = []
    for setup in setups:
        try:
            results.append(evaluate_setup(args, setup, many=len(setups) > 1))
        except (FileNotFoundError, ValueError) as error:
            raise SystemExit(f"rag-titan evaluate: {error}")
    if len(results) > 1:
        print(comparison_table(results))
    if args.fail_on_regression and any(item["report"].get("regressions") for item in results):
        raise SystemExit(1)
    if args.fail_on_critical and any(gate_blocks(item["report"]["analysis"]["critical"])
                                     for item in results):
        raise SystemExit(1)


def evaluate_setup(args, setup, many):
    """Run one setup, analyse and save its report, print its summary."""
    rag = RAGTitan(rag_type=setup["rag_type"], settings=setup["settings"])
    dataset = with_blocks(args, collect_dataset(rag, args.files, args.golden,
                                                include_embeddings=True))
    report = RAGEvaluator(k=args.k).evaluate(**dataset)
    report["analysis"] = analyze(report, dataset, args.golden, k=args.k)
    manager = ReportManager()
    if args.baseline:
        baseline = manager.load_json(args.baseline)
        add_baseline(report, manager.compare_with_baseline(report, baseline))

    path = output_path(args.output, setup["name"], many)
    manager.save_json(report, path)
    manager.save_markdown(report, path.with_suffix(".md"))
    print(f"\n=== {setup['name']} ===" if many else "")
    print(f"Reports saved: {path} and {path.with_suffix('.md')}")
    print(report["analysis"]["summary"])
    for line in blocks_lines(dataset, report) + baseline_lines(report) + \
            critical_report_lines(report):
        print(line)
    return {"name": setup["name"], "report": report}


def check_critical_option(args, records):
    """
    Stop before any model call when --fail-on-critical has nothing to check.

    Args:
        args: the parsed options.
        records: the golden questions that will be asked.
    """
    if getattr(args, "fail_on_critical", False) and not critical_ids(records):
        raise SystemExit("rag-titan evaluate: --fail-on-critical, but no golden question is "
                         "marked critical; mark them: rag-titan golden critical FILE --ids ...")


def finish_critical(args, report):
    """
    Print the critical questions' gate of one report; exit with 1 when --fail-on-critical
    is given and the gate blocks.

    Args:
        args: the parsed options.
        report: the report, with its "analysis".
    """
    for line in critical_report_lines(report):
        print(line)
    if args.fail_on_critical and gate_blocks((report.get("analysis") or {}).get("critical")):
        raise SystemExit(1)


def critical_report_lines(report):
    """The critical questions' gate of a report, after a blank line ([] without any)."""
    analysis = report.get("analysis") or {}
    lines = critical_lines(analysis.get("critical"), analysis.get("failures"))
    return [""] + lines if lines else []


def output_path(output, name, many):
    """The JSON report path: the --output path, with the setup name added for several setups."""
    path = Path(output)
    if not many:
        return path
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return path.with_name(f"{path.stem}-{slug}{path.suffix or '.json'}")


def baseline_lines(report):
    """What got worse than the baseline, and what only moved within noise."""
    if "regressions" not in report:
        return []
    names = ", ".join(item["metric"] for item in report["regressions"]) or "none"
    lines = ["", f"Regressions against the baseline: {names}"]
    if report.get("within_noise"):
        moved = ", ".join(item["metric"] for item in report["within_noise"])
        lines.append(f"Moved, but within the noise of these questions: {moved}")
    return lines


def comparison_table(results):
    """One line per setup: overall score and task success with its range."""
    lines = ["", "Setups compared", f"  {'setup':<40} {'overall':>8}  task success"]
    for item in results:
        report, analysis = item["report"], item["report"]["analysis"]
        score = report["scorecard"]["overall"]["score"]
        success = analysis["task_success"]
        shown = "n/a" if not success else (f"{success['rate']:.2f} [{success['interval'][0]:.2f}"
                                            f" to {success['interval'][1]:.2f}]")
        lines.append(f"  {item['name']:<40} {'n/a' if score is None else f'{score:.1f}':>8}  "
                     f"{shown}")
    return "\n".join(lines)
