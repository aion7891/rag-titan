"""
`rag-titan evaluate --files docs/ --auto`: from your documents to a scored RAG in one command.

    rag-titan evaluate --files docs/ --auto                  # golden.json: reused, or written
    rag-titan evaluate --files docs/ --auto --judge          # judged too; scores judged ones
    rag-titan evaluate --files docs/ --auto --size 100 --brief golden-brief.md
    rag-titan evaluate --files docs/ --auto --regenerate     # the documents changed: a new set

1. The golden set (--golden, default golden.json): reused when it is there, written by the
   models of your settings when it is not (rag-titan golden --size). It is never overwritten:
   --regenerate writes golden-v2.json (or -v3, ...) and uses that one.
2. With --judge, two blind judges check it (rag-titan golden judge): only records that are new
   or changed cost calls, the others come from the cache.
3. The documents are compared with the fingerprints written with the set: a document that
   changed, was added or was removed is named, because its questions may be out of date.
4. The RAG is scored (rag-titan evaluate --golden) on the questions checked enough: judged
   (the judge passed them, or a person checked them) with --judge, auto (also accepted by the
   generator) without; --require-validated picks another level. A notice says how many
   questions there are, how they were checked, and how many are scored.
"""

from pathlib import Path

from rag_titan.cli_evaluate_golden import LEVELS
from rag_titan.evaluation.adapters.documents import expand_files
from rag_titan.evaluation.critical import check_critical_trusted
from rag_titan.evaluation.generate.fingerprints import (
    changed_documents,
    read_documents,
    saved_fingerprints,
)
from rag_titan.evaluation.golden import load_golden
from rag_titan.evaluation.trust import is_trusted, trust_notice

DEFAULT_GOLDEN = "golden.json"


def add_auto_options(evaluate):
    """Describe the options of `rag-titan evaluate --auto`."""
    evaluate.add_argument("--auto", action="store_true",
                          help="with --files: reuse golden.json or write one with the models, "
                               "then score the RAG on it (see --judge, --regenerate)")
    evaluate.add_argument("--size", type=int, default=50,
                          help="with --auto: how many questions a new golden set gets")
    evaluate.add_argument("--judge", action="store_true",
                          help="with --auto: two blind judges check the golden set; only the "
                               "questions they pass (or a person checked) are scored")
    evaluate.add_argument("--regenerate", action="store_true",
                          help="with --auto: write a new golden set (golden-v2.json, ...) even "
                               "when one is there")
    evaluate.add_argument("--brief", help="with --auto: what to test, for a new golden set and "
                                          "the judges (rag-titan golden brief)")
    evaluate.add_argument("--verifier-model",
                          help="with --auto: the model that checks a new golden set")


def check_auto_options(args):
    """Stop with a clear message for options that do not go with --auto, or need it."""
    if not args.auto:
        used = [name for name, on in (("--judge", args.judge), ("--regenerate", args.regenerate),
                                      ("--brief", args.brief),
                                      ("--verifier-model", args.verifier_model)) if on]
        if used:
            raise SystemExit(f"rag-titan evaluate: {', '.join(used)} go with --auto")
        return False
    others = [name for name, on in (("--input", args.input), ("--questions", args.questions),
                                    ("--runs", args.runs),
                                    ("--retrieval-only", args.retrieval_only)) if on]
    if others:
        raise SystemExit(f"rag-titan evaluate --auto: drop {', '.join(others)}: --auto asks "
                         "the golden questions of --files")
    if not args.files:
        raise SystemExit("rag-titan evaluate --auto: give --files, the documents to test")
    if args.size < 1:
        raise SystemExit("rag-titan evaluate --auto: --size must be at least 1")
    if args.fail_on_regression and not args.baseline:
        raise SystemExit("rag-titan evaluate: --fail-on-regression needs --baseline")
    return True


def run_evaluate_auto(args, setups):
    """Get the golden set (reuse, write or judge it), then score every setup on it."""
    from rag_titan.cli_evaluate_golden import run_evaluate_golden
    try:
        args.files = expand_files(args.files)      # docs/ -> its files: the RAG indexes files
    except FileNotFoundError as error:
        raise SystemExit(f"rag-titan evaluate --auto: {error}")
    path = golden_set(args)
    print()
    for line in freshness_lines(path, args.files):
        print(line)
    word = args.require_validated or ("judged" if args.judge else "auto")
    records = load_golden(str(path))
    try:          # a critical question is never left out without a word
        check_critical_trusted(records, LEVELS[word])
    except ValueError as error:
        raise SystemExit(f"rag-titan evaluate --auto: {error} (rag-titan golden judge {path} "
                         "--files ...)")
    used = [record for record in records if is_trusted(record, LEVELS[word])]
    print(trust_notice(records, used, word, path))
    if not used:
        raise SystemExit("rag-titan evaluate --auto: no golden question is checked enough to "
                         f"score with; review them: rag-titan golden review {path}")
    args.golden, args.require_validated = used, None   # the questions to ask, all trusted
    run_evaluate_golden(args, setups)


def golden_set(args):
    """The golden file to use: the one there, or a new one; judged with --judge."""
    path = Path(args.golden or DEFAULT_GOLDEN)
    if path.exists() and not args.regenerate:
        print(f"Using {path} (to write a new set: --regenerate).")
    else:
        path = Path(_generate(args, path)["path"])
    if args.judge:
        print()
        _judge(args, path)
    return path


def _judge(args, path):
    """Judge the golden file with the default judges (rag-titan golden judge picks others)."""
    from rag_titan.config import get_settings
    from rag_titan.evaluation.judge import judge_golden
    from rag_titan.evaluation.judge.models import ROLES, role_models
    try:
        models = role_models(get_settings(), {role: (None, None) for role in ROLES})
        result = judge_golden(str(path), files=args.files, brief=args.brief, **models)
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"rag-titan evaluate --auto: {error}")
    if result["summary"]["stopped"]:
        raise SystemExit("rag-titan evaluate --auto: the judges stopped before the end; run "
                         "the same command again to go on")


def _generate(args, path):
    """Write a new golden set next to path with the models of the settings."""
    from rag_titan.config import get_settings
    from rag_titan.evaluation.generate import generate_golden
    from rag_titan.factory import build_llm
    from rag_titan.verifier_llm import build_verifier_llm
    settings = get_settings()
    try:
        return generate_golden(files=args.files, size=args.size, llm=build_llm(settings),
                               verifier=build_verifier_llm(settings, None, args.verifier_model),
                               output=path, brief=args.brief)
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"rag-titan evaluate --auto: {error}")


def freshness_lines(path, files):
    """Whether the documents changed since the golden set was written, in a few lines."""
    changes = changed_documents(saved_fingerprints(path), read_documents(files))
    if changes is None:
        return [f"Note: cannot tell if the documents changed since {path} was written (no "
                "fingerprints: written by hand, or before rag-titan 0.16.6)."]
    named = [f"{kind} {', '.join(names)}" for kind, names in changes.items() if names]
    if not named:
        return [f"The documents are the ones {path} was written from."]
    return [f"Warning: the documents changed since {path} was written: {'; '.join(named)}.",
            "  Questions on them may be out of date: check them in rag-titan golden review, "
            "or write a new set with --regenerate."]
