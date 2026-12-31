"""
`rag-titan golden from-report FILE --report REPORT --files docs/`: new tests where it broke.

    rag-titan evaluate --golden golden.json --files docs/ --output rag_report.json
    rag-titan golden from-report golden.json --report rag_report.json --files docs/
    rag-titan golden review golden.from-report.json          # keep, edit or drop each draft

For each failed answerable question of the report: one rewrite in other words and one near
miss the documents do not answer, checked like generated questions, tagged "from_failure".
The writing model is the one of your settings; --verifier-model checks (as with --size). The
drafts are never added to the golden file: review them, then copy the ones to keep. See
evaluation/generate/from_report.py.
"""

from rag_titan.config import get_settings
from rag_titan.evaluation.generate.from_report import golden_from_report
from rag_titan.factory import build_llm
from rag_titan.verifier_llm import build_verifier_llm

# options of other actions that `golden from-report` does not take: (option, args attribute)
NOT_WITH_FROM_REPORT = [("--questions", "questions"), ("--size", "size"),
                        ("--verify", "verify"), ("--judge", "judge"), ("--brief", "brief"),
                        ("--ids", "ids")]
SHOWN_DROPS = 3


def add_from_report_options(golden):
    """Describe the option of `rag-titan golden from-report`."""
    golden.add_argument("--report", help="with `golden from-report`: the report of rag-titan "
                                         "evaluate whose failed questions get new drafts")


def check_report_option(args):
    """Stop with a clear message when --report is given without `golden from-report`."""
    if args.report and args.action != "from-report":
        raise SystemExit("rag-titan golden: --report goes with rag-titan golden from-report "
                         "FILE --report REPORT --files ...")


def run_from_report(args):
    """Write drafts for the failed questions of the report and say how to review them."""
    if not args.file or not args.report or not args.files:
        raise SystemExit("rag-titan golden from-report: give the golden file, --report and "
                         "--files, for example rag-titan golden from-report golden.json "
                         "--report rag_report.json --files docs/")
    others = [name for name, key in NOT_WITH_FROM_REPORT if getattr(args, key, None)]
    if others:
        raise SystemExit(f"rag-titan golden from-report: drop {', '.join(others)}")
    settings = get_settings()
    try:
        llm = build_llm(settings)
        verifier = build_verifier_llm(settings, args.verifier_provider, args.verifier_model)
        result = golden_from_report(args.report, args.file, files=args.files, llm=llm,
                                    verifier=verifier, workspace=args.workspace,
                                    max_calls=args.max_calls)
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"rag-titan golden from-report: {error}")
    print("\n".join(from_report_lines(result)))
    if result["stopped"]:
        raise SystemExit(f"rag-titan golden from-report: stopped before the end: "
                         f"{result['stopped']}")


def from_report_lines(result):
    """
    What a run did, in a few lines.

    Args:
        result: golden_from_report()'s result.
    """
    if not result["failed"]:
        return ["golden from-report: the report has no failed question: nothing to write."]
    lines = [f"golden from-report: {result['failed']} failed "
             f"{'question' if result['failed'] == 1 else 'questions'}, {result['asked']} "
             f"used: {result['rewrites']} {_plural(result['rewrites'], 'rewrite')} and "
             f"{result['near_misses']} {_plural(result['near_misses'], 'near miss')} written."]
    if result["unknown"]:
        lines.append(f"{result['unknown']} not in the golden file (another set's report?).")
    if result["skipped"]:
        lines.append(f"{result['skipped']} skipped: unanswerable, or without an answer or "
                     "evidence that is in --files.")
    if result["path"]:
        lines.append(f"Drafts: {result['path']} (the dropped ones and why: "
                     f"{result['path'].removesuffix('.json')}.candidates.jsonl)")
    for question_id, why in result["dropped"][:SHOWN_DROPS]:
        lines.append(f"  dropped a draft of {question_id}: {why}")
    if not result["drafts"] and result["asked"]:
        lines.append("No draft passed the checks: nothing was written.")
    if result["drafts"]:
        lines.append(f"Review them: rag-titan golden review {result['path']}; then copy the "
                     "ones to keep into your golden file.")
    return lines


def _plural(count, word):
    """The word, with "es" or "s" when count is not 1."""
    if count == 1:
        return word
    return f"{word}es" if word.endswith("s") else f"{word}s"
