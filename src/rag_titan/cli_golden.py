"""
`rag-titan golden`: write a first draft of your golden questions.

    rag-titan golden --questions questions.txt --files policy.md --output golden.json
    rag-titan golden --files docs/ --size 50                     # written and checked by models
    rag-titan golden --files docs/ --questions questions.txt --verify
    rag-titan golden review golden.json                         # a person checks each one
    rag-titan golden audit golden.json --size 100               # or a random sample
    rag-titan golden brief --files docs/                        # say what to test
    rag-titan golden judge golden.json --files docs/            # two blind judges check it
    rag-titan golden --files docs/ --size 50 --judge            # write it, then judge it
    rag-titan golden score golden.json --files docs/            # how good is the set?
    rag-titan golden critical golden.json --ids g-0003          # a release must pass it
    rag-titan golden split golden.json --test 0.3               # keep a test part aside
    rag-titan golden suggest golden.json                        # answer keys to accept in review
    rag-titan golden sizes golden.json --files docs/            # short, long, crossing evidence
    rag-titan golden distractors golden.json --files docs/      # look-alikes that do not answer
    rag-titan golden from-report golden.json --report rag_report.json --files docs/

questions.txt holds one question per line (a JSON list of texts works too).
With --files, every question gets a suggested evidence sentence from them. With --size or
--verify, models write or check the questions (see cli_golden_generate.py).
"""

import importlib
import json
from pathlib import Path

from rag_titan.evaluation.golden_template import make_golden_template
from rag_titan.loaders import load_document

# `rag-titan golden ACTION FILE` -> (module, function) that runs it; judge is run by run_golden
RUNNERS = {"score": ("cli_golden_score", "run_score"),
           "critical": ("cli_golden_critical", "run_critical"),
           "split": ("cli_golden_split", "run_split"),
           "brief": ("cli_golden_brief", "run_brief"),
           "review": ("cli_golden_review", "run_review"),
           "audit": ("cli_golden_review", "run_review"),
           "suggest": ("cli_golden_suggest", "run_suggest"),
           "sizes": ("cli_golden_sizes", "run_sizes"),
           "distractors": ("cli_golden_distractors", "run_distractors"),
           "from-report": ("cli_golden_from_report", "run_from_report")}


def add_golden_command(commands):
    """Add the `golden` command to the CLI's sub-commands."""
    golden = commands.add_parser("golden", help="write golden questions: a template, or "
                                                "generated and checked by models")
    golden.add_argument("--questions",
                        help="text file with one question per line, or a JSON list of texts")
    golden.add_argument("--files", nargs="+", help="your documents, to suggest evidence quotes")
    golden.add_argument("--output", default="golden.json", help="where to write the template")
    golden.add_argument("--force", action="store_true",
                        help="overwrite --output if it exists (you lose your edits); with "
                             "`golden split`: replace the parts; with `golden suggest` "
                             "or `distractors`: ask again")
    golden.add_argument("--log-level", default="WARNING", help="DEBUG, INFO or WARNING")
    from rag_titan.cli_golden_brief import add_brief_options
    from rag_titan.cli_golden_critical import add_critical_options
    from rag_titan.cli_golden_from_report import add_from_report_options
    from rag_titan.cli_golden_generate import add_generate_options
    from rag_titan.cli_golden_judge import add_judge_options
    from rag_titan.cli_golden_review import add_review_arguments
    from rag_titan.cli_golden_score import add_score_options
    from rag_titan.cli_golden_split import add_split_options
    add_generate_options(golden)
    add_review_arguments(golden)
    add_brief_options(golden)
    add_judge_options(golden)
    add_score_options(golden)
    add_critical_options(golden)
    add_split_options(golden)
    add_from_report_options(golden)


def read_questions(path):
    """Return the question texts of a .txt file (one per line) or a JSON list."""
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"rag-titan golden: questions file not found: {path}")
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        try:
            return json.loads(text)
        except json.JSONDecodeError as error:
            raise SystemExit(f"rag-titan golden: {path} is not valid JSON: {error.msg}")
    return [line.strip() for line in text.splitlines() if line.strip()]


def run_golden(args):
    """Write the template (or, with --size or --verify, use the models) and say what is next."""
    from rag_titan.cli_golden_critical import check_critical_options
    from rag_titan.cli_golden_from_report import check_report_option
    from rag_titan.cli_golden_generate import check_generate_options
    from rag_titan.cli_golden_judge import check_judge_after, judge_options_used, run_judge
    from rag_titan.cli_golden_review import check_by_option
    from rag_titan.cli_golden_score import check_score_options, score_line
    from rag_titan.cli_golden_split import check_split_options
    for check in (check_score_options, check_critical_options, check_split_options,
                  check_by_option, check_report_option):
        check(args)
    if args.action == "judge":
        run_judge(args)
        if not args.check:
            _print_score(score_line(args.file, args.files, args.brief))
        return
    if args.judge:
        check_judge_after(args)
    elif judge_options_used(args) and args.action not in ("suggest", "distractors"):
        raise SystemExit(f"rag-titan golden: {', '.join(judge_options_used(args))} go with "
                         "rag-titan golden judge FILE, or with --size N --judge")
    if args.action:
        _run_action(args)
    elif check_generate_options(args):
        _generate(args)
    else:
        _write_template(args)


def _run_action(args):
    """Run `golden score`, `critical`, `split`, `brief`, `review`, `audit` and the others."""
    module_name, function = RUNNERS[args.action]
    getattr(importlib.import_module(f"rag_titan.{module_name}"), function)(args)


def _generate(args):
    """`golden --size N` or `--verify`: write the set, judge it with --judge, print its score."""
    from rag_titan.cli_golden_generate import run_generate
    from rag_titan.cli_golden_score import score_line
    path = (run_generate(args) or {}).get("path")
    if args.judge:
        _judge_new_set(args, path)
    if path:
        _print_score(score_line(path, args.files, args.brief))


def _write_template(args):
    """Write the golden template of --questions, with suggested evidence from --files."""
    if not args.questions:
        raise SystemExit("rag-titan golden: give --questions (a template to fill in), or "
                         "--files with --size (generated by a model)")
    output = Path(args.output)
    if output.exists() and not args.force:
        # a reviewed golden file is hours of work: never overwrite it silently
        raise SystemExit(f"rag-titan golden: {output} already exists; "
                         "pick another --output or add --force")

    documents = None
    if args.files:
        loaded = [load_document(path) for path in args.files]
        documents = {document["source"]: document["text"] for document in loaded}

    try:
        records = make_golden_template(read_questions(args.questions), documents)
    except ValueError as error:
        raise SystemExit(f"rag-titan golden: {error}")

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    suggested = sum(bool(record["expected_evidence"]) for record in records)
    print(f"Wrote {output}: {len(records)} questions, {suggested} with a suggested evidence quote.")
    print("Next: for every question, check the quote, write expected_answer and "
          "required_facts, then set validated to true.")


def _judge_new_set(args, path):
    """`golden --size N --judge`: judge the set just written (it is in golden.json, or -v2...)."""
    from rag_titan.cli_golden_judge import judge_file
    print()
    judge_file(args, path, f"rag-titan golden judge {path} --files {' '.join(args.files)}")


def _print_score(line):
    """Print the score line of a set just written or judged, after a blank line."""
    if line:
        print()
        print(line)
