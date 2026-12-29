"""
`rag-titan golden judge FILE`: check the quality of a golden set with two blind judges.

    rag-titan golden judge golden.json --files docs/
    rag-titan golden judge golden.json --files docs/ --brief golden-brief.md
    rag-titan golden judge golden.json --files docs/ --reviewer-provider anthropic
    rag-titan golden judge golden.json --files docs/ --only fix,unsure    # judge again
    rag-titan golden judge golden.json --check                            # CI: no model

The judge is gemma4:latest and the reviewer gemma3:4b, both local (Ollama), unless you pick
others; the adjudicator is the judge. A cloud provider reads only its own key variable
(ANTHROPIC_API_KEY, OPENAI_API_KEY, GEMINI_API_KEY, ...). Each record gets a verdict in its
"validation" and golden.judge.json keeps them all. See evaluation/judge/run.py.
"""

from rag_titan.config import get_settings
from rag_titan.evaluation.judge import check_verdicts, judge_golden
from rag_titan.evaluation.judge.models import ROLES, role_models

SHOWN_PROBLEMS = 10


def add_judge_options(golden):
    """Describe the options of `rag-titan golden judge`."""
    for role, about in (("judge", "judge A (default gemma4:latest on Ollama)"),
                        ("reviewer", "judge B, blind (default gemma3:4b on Ollama)"),
                        ("adjudicator", "the adjudicator of disagreements (default: the "
                                        "judge)")):
        golden.add_argument(f"--{role}-provider", help=f"with `golden judge`: the provider of "
                                                       f"{about}, e.g. anthropic or gemini")
        golden.add_argument(f"--{role}-model", help=f"with `golden judge`: the model of {about}")
    golden.add_argument("--only", help="with `golden judge`: judge again only these last "
                                       "verdicts, e.g. fix,unsure (also pass, new)")
    golden.add_argument("--check", action="store_true",
                        help="with `golden judge`: check with no model that every verdict is "
                             "up to date (for CI)")


def judge_options_used(args):
    """The judge options given on the command line, for a clear message elsewhere."""
    names = [f"--{role}-{part}" for role in ROLES for part in ("provider", "model")
             if getattr(args, f"{role}_{part}", None)]
    return names + [name for name, used in (("--only", args.only), ("--check", args.check))
                    if used]


def run_judge(args):
    """Run `golden judge FILE`, or `golden judge FILE --check`."""
    _check_options(args)
    try:
        if args.check:
            _check(args)
            return
        models = role_models(get_settings(), {
            role: (getattr(args, f"{role}_provider"), getattr(args, f"{role}_model"))
            for role in ROLES})
        result = judge_golden(args.file, files=args.files, brief=args.brief,
                              workspace=args.workspace, workers=args.workers,
                              max_calls=args.max_calls, only=args.only, **models)
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"rag-titan golden judge: {error}")
    if result["summary"]["stopped"]:
        raise SystemExit("rag-titan golden judge: stopped before the end; run the same "
                         "command again to go on")


def _check_options(args):
    """Stop with a clear message for options that do not go with `golden judge`."""
    if not args.file:
        raise SystemExit("rag-titan golden judge: give the golden file, for example "
                         "rag-titan golden judge golden.json --files docs/")
    others = [name for name, used in (("--questions", args.questions), ("--size", args.size),
                                      ("--verify", args.verify), ("--mix", args.mix),
                                      ("--styles", args.styles)) if used]
    if others:
        raise SystemExit(f"rag-titan golden judge: drop {', '.join(others)}: the judge checks "
                         "a golden file")
    if args.check and judge_options_used(args) != ["--check"]:
        raise SystemExit("rag-titan golden judge --check: uses the models the set was judged "
                         "with; drop the model options and --only")
    if not args.check and not args.files:
        raise SystemExit("rag-titan golden judge: give --files, the documents the records "
                         "quote")


def _check(args):
    """Print that every verdict is up to date, or stop with the records that are not."""
    result = check_verdicts(args.file, files=args.files, brief=args.brief)
    problems = result["problems"]
    if not problems:
        print(f"golden judge --check: all {result['checked']} verdicts are up to date.")
        return
    shown = [f"  {item['id']}: {item['problem']}" for item in problems[:SHOWN_PROBLEMS]]
    more = len(problems) - SHOWN_PROBLEMS
    if more > 0:
        shown.append(f"  ... and {more} more")
    raise SystemExit("\n".join([f"golden judge --check: {len(problems)} of {result['checked']} "
                                "verdicts are not up to date:", *shown,
                                f"Judge them: rag-titan golden judge {args.file} --files ..."]))
