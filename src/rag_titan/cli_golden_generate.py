"""
`rag-titan golden --size` and `--verify`: golden questions written or checked by a model.

    rag-titan golden --files docs/ --size 50
    rag-titan golden --files docs/ --size 50 --verifier-model qwen3:4b --workers 4
    rag-titan golden --files docs/ --size 50 --verifier-provider anthropic
    rag-titan golden --files docs/ --size 50 --mix "fact=3,multi_hop=2" --styles none
    rag-titan golden --files docs/ --size 50 --brief golden-brief.md
    rag-titan golden --files docs/ --questions questions.txt --verify

The writing model is the one of your settings (LLM_PROVIDER, LLM_MODEL); --verifier-model
picks the checking model (a different model is the better check) and --verifier-provider
its provider, which then uses only its own key variable (see verifier_llm.py). --mix and
--styles set the shares of the question types and wordings (see cli_shares.py).
"""

from rag_titan.cli_golden import read_questions
from rag_titan.cli_shares import parse_shares
from rag_titan.config import get_settings
from rag_titan.evaluation.generate import STYLE_MIX, TYPE_MIX, generate_golden
from rag_titan.evaluation.generate.from_questions import golden_from_questions
from rag_titan.evaluation.generate.styles import style_counts
from rag_titan.factory import build_llm
from rag_titan.verifier_llm import build_verifier_llm


def add_generate_options(golden):
    """Describe the options of the model-based modes of `rag-titan golden`."""
    golden.add_argument("--size", type=int, help="generate this many questions from --files")
    golden.add_argument("--verify", action="store_true",
                        help="with --questions: find and check the evidence with the models")
    golden.add_argument("--verifier-model", help="the model that checks the questions "
                                                 "(default: the writing model)")
    golden.add_argument("--verifier-provider",
                        help="the checking model's provider, for example anthropic or "
                             "openai (default: the writing model's)")
    golden.add_argument("--mix", help="shares of the question types, e.g. "
                                      f"\"fact=3,multi_hop=2\" (default: {_shares(TYPE_MIX)})")
    golden.add_argument("--styles", help="shares of the wordings, e.g. \"natural=7,keyword=3\", "
                                         "or none for natural questions only (default: "
                                         f"{_shares(STYLE_MIX)})")
    golden.add_argument("--workers", type=int, default=1, help="model calls at the same time")
    golden.add_argument("--max-calls", type=int, help="the most real calls to each model")
    golden.add_argument("--seed", type=int, default=0, help="the same seed gives the same set")
    golden.add_argument("--workspace", default=".rag_titan_eval",
                        help="folder of the reply cache (a rerun is free)")
    golden.add_argument("--include-review", action="store_true",
                        help="also write the questions waiting for review")
    golden.add_argument("--keep-parametric", action="store_true",
                        help="keep questions answered right without the documents")


def _shares(mix):
    """A default mix for the help text: "fact=30,procedural=15,..."."""
    return ",".join(f"{name}={round(share * 100)}" for name, share in mix.items())


def check_generate_options(args):
    """Stop with a clear message for options that do not go together."""
    if args.size is None and (args.mix or args.styles or args.brief):
        raise SystemExit("rag-titan golden: --mix, --styles and --brief go with --size")
    if args.size is None and not args.verify:
        return False
    if not args.files:
        raise SystemExit("rag-titan golden: --size and --verify need --files")
    if args.size is not None and (args.questions or args.verify):
        raise SystemExit("rag-titan golden: give --size, or --questions with --verify, not both")
    if args.verify and not args.questions:
        raise SystemExit("rag-titan golden: --verify needs --questions")
    if args.size is not None and args.size < 1:
        raise SystemExit("rag-titan golden: --size must be at least 1")
    try:
        args.mix_shares = parse_shares(args.mix, TYPE_MIX, "--mix") if args.mix else None
        args.style_shares = STYLE_MIX if args.styles is None else \
            parse_shares(args.styles, STYLE_MIX, "--styles", allow_none=True)
        if args.size is not None:
            style_counts(args.size, args.style_shares)      # natural must stay: checked now
    except ValueError as error:
        raise SystemExit(f"rag-titan golden: {error}")
    return True


def run_generate(args):
    """Generate or verify golden questions with the models of the settings."""
    settings = get_settings()
    try:
        llm = build_llm(settings)
        verifier = build_verifier_llm(settings, args.verifier_provider, args.verifier_model)
        if args.size is not None:
            generate_golden(files=args.files, size=args.size, llm=llm, verifier=verifier,
                            output=args.output, workspace=args.workspace, seed=args.seed,
                            mix=args.mix_shares, styles=args.style_shares,
                            workers=args.workers, max_calls=args.max_calls,
                            keep_parametric=args.keep_parametric,
                            include_review=args.include_review, brief=args.brief)
        else:
            golden_from_questions(read_questions(args.questions), files=args.files, llm=llm,
                                  verifier=verifier, output=args.output,
                                  workspace=args.workspace, max_calls=args.max_calls)
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"rag-titan golden: {error}")
