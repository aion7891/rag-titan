"""
`rag-titan golden review FILE` and `rag-titan golden audit FILE`: a person checks the labels.
(`golden brief` and `golden judge` share these words: see cli_golden_brief.py and
cli_golden_judge.py.)

    rag-titan golden review golden.json              # every question, one at a time
    rag-titan golden audit golden.json --size 100    # a random sample decides for the batch
    rag-titan golden review golden.json --by "Asha"  # keep the reviewer's name and the date

Both save after every answer and keep golden.original.json; wrong questions go to
golden.rejected.jsonl. See evaluation/generate/review.py and audit.py.
"""

from rag_titan.evaluation.generate.audit import audit_golden
from rag_titan.evaluation.generate.review import review_golden
from rag_titan.evaluation.generate.review_files import reviewer_name

ACTIONS = ["review", "audit", "brief", "judge", "score", "critical", "split", "suggest",
           "sizes", "distractors", "from-report"]
DEFAULT_AUDIT_SIZE = 100


def add_review_arguments(golden):
    """Describe the words `review FILE`, `audit FILE` and `brief [FILE]` of `rag-titan golden`."""
    golden.add_argument("action", nargs="?", choices=ACTIONS,
                        help="review: check every question; audit: check a random sample "
                             "(--size, default 100) and accept the batch when it is good; "
                             "brief: write the brief that says what to test; judge: two "
                             "blind models check every question; score: how good the set "
                             "is, by code; critical: mark the questions a release must "
                             "pass; split: keep a test part aside; suggest: a model "
                             "suggests answer keys for review; sizes: label how big each "
                             "evidence is (--files); distractors: a model adds "
                             "look-alikes that do not answer (--files); from-report: "
                             "new drafts where a report failed (--report, --files)")
    golden.add_argument("file", nargs="?", help="the golden file to review, audit, judge, "
                                                "score, mark, split, suggest for, size or add "
                                                "distractors to, the set of from-report, or "
                                                "the brief file to write (default "
                                                "golden-brief.md)")
    golden.add_argument("--by", help="with `golden review` or `audit`: the reviewer's name, "
                                     "kept with each decision (default: RAG_TITAN_REVIEWER, "
                                     "else only the date)")


def check_by_option(args):
    """Stop with a clear message when --by is given without `golden review` or `audit`."""
    if args.by is not None and args.action not in ("review", "audit"):
        raise SystemExit("rag-titan golden: --by goes with rag-titan golden review FILE or "
                         "audit FILE")


def run_review(args):
    """Run `golden review` or `golden audit` on the file."""
    if not args.file:
        raise SystemExit(f"rag-titan golden {args.action}: give the golden file, for example "
                         f"rag-titan golden {args.action} golden.json")
    if args.questions or args.verify or args.files:
        raise SystemExit(f"rag-titan golden {args.action}: works on a golden file alone; "
                         "drop --questions, --files and --verify")
    if args.action == "review" and args.size is not None:
        raise SystemExit("rag-titan golden review: checks every question; for a sample use "
                         "rag-titan golden audit FILE --size N")
    try:
        by = reviewer_name(args.by)
        if args.action == "review":
            review_golden(args.file, by=by)
        else:
            audit_golden(args.file, size=args.size or DEFAULT_AUDIT_SIZE, seed=args.seed, by=by)
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"rag-titan golden {args.action}: {error}")
