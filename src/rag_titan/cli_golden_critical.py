"""
`rag-titan golden critical FILE`: mark the golden questions a release must never get wrong.

    rag-titan golden critical golden.json                          # list the critical ones
    rag-titan golden critical golden.json --ids g-0003 g-0017      # mark these
    rag-titan golden critical golden.json --from-risks --brief golden-brief.md
    rag-titan golden critical golden.json --ids g-0017 --unmark    # take the mark away
    rag-titan golden critical golden.json --unmark                 # from every question

Then `rag-titan evaluate ... --fail-on-critical` exits with 1 when one of them does not pass.
--from-risks marks the questions that cover one of the brief's Risks (by words, see
evaluation/golden_score/risks.py): read the list it prints. See evaluation/critical.py.
"""

from rag_titan.evaluation.brief import load_brief
from rag_titan.evaluation.critical import critical_ids, mark_critical
from rag_titan.evaluation.golden import load_golden

NOT_WITH_CRITICAL = (("--questions", "questions"), ("--size", "size"), ("--files", "files"),
                     ("--verify", "verify"), ("--judge", "judge"))


def add_critical_options(golden):
    """Describe the options of `rag-titan golden critical`."""
    golden.add_argument("--ids", nargs="+", help="with `golden critical`: the question ids to "
                                                 "mark; with `golden suggest` or `distractors`: "
                                                 "ask about these only")
    golden.add_argument("--from-risks", action="store_true",
                        help="with `golden critical`: mark the questions that cover the "
                             "Risks of --brief")
    golden.add_argument("--unmark", action="store_true",
                        help="with `golden critical`: take the mark away (from --ids, or "
                             "from every question)")


def check_critical_options(args):
    """Stop with a clear message when a critical option is given without `golden critical`."""
    used = [name for name, on in (("--ids", args.ids), ("--from-risks", args.from_risks),
                                  ("--unmark", args.unmark)) if on]
    if used == ["--ids"] and args.action in ("suggest", "distractors"):
        return                       # `--ids` asks about these questions only
    if used and args.action != "critical":
        raise SystemExit(f"rag-titan golden: {', '.join(used)} go with rag-titan golden "
                         "critical FILE")


def run_critical(args):
    """List, mark or unmark the critical questions of the golden file."""
    if not args.file:
        raise SystemExit("rag-titan golden critical: give the golden file, for example "
                         "rag-titan golden critical golden.json --ids g-0003")
    others = [name for name, key in NOT_WITH_CRITICAL if getattr(args, key, None)]
    if others:
        raise SystemExit(f"rag-titan golden critical: drop {', '.join(others)}")
    if args.from_risks != bool(args.brief):
        raise SystemExit("rag-titan golden critical: --from-risks and --brief go together")
    try:
        if not (args.ids or args.from_risks or args.unmark):
            _list(load_golden(args.file))
            return
        result = mark_critical(args.file, ids=args.ids, unmark=args.unmark,
                               from_risks=load_brief(args.brief) if args.from_risks else None)
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"rag-titan golden critical: {error}")
    for risk, ids in result["risks"].items():
        print(f"  risk \"{risk}\": {', '.join(ids) if ids else 'no question covers it'}")
    word = "Unmarked" if args.unmark else "Marked"
    print(f"{word} {_questions(len(result['changed']))} in {args.file}; "
          f"{_critical_now(len(result['critical']))}.")
    if result["critical"] and not args.unmark:
        print("Gate a release on them: rag-titan evaluate --files docs/ --golden "
              f"{args.file} --fail-on-critical")


def _list(records):
    """Print the ids of the critical questions with their question."""
    ids = set(critical_ids(records))
    print(f"{len(ids)} of {_questions(len(records))} {'is' if len(ids) == 1 else 'are'} "
          "critical.")
    for record in records:
        if record["id"] in ids:
            print(f"  {record['id']}: {record['question']}")


def _questions(count):
    """A count of questions in words: 1 question, 2 questions."""
    return f"{count} question" + ("" if count == 1 else "s")


def _critical_now(count):
    """How many are critical now, in words: 1 is critical now, 6 are critical now."""
    return f"{count} {'is' if count == 1 else 'are'} critical now"
