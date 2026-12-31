"""
`rag-titan golden split FILE`: keep part of the golden set aside, to score once at the end.

    rag-titan golden split golden.json                    # 30% to golden.test.json
    rag-titan golden split golden.json --test 0.2 --seed 1
    rag-titan golden split golden.json --force            # replace an earlier split

Writes golden.tune.json (try settings on these as often as you like) and golden.test.json
(score on these once, when the settings are chosen). Questions that share evidence stay on
one side; critical questions are in both. See evaluation/golden_split.py.
"""

import json
from pathlib import Path

from rag_titan.evaluation.golden import load_golden
from rag_titan.evaluation.golden_split import split_golden

DEFAULT_TEST = 0.3
NOT_WITH_SPLIT = (("--questions", "questions"), ("--size", "size"), ("--files", "files"),
                  ("--verify", "verify"), ("--judge", "judge"), ("--brief", "brief"))


def add_split_options(golden):
    """Describe the options of `rag-titan golden split`."""
    golden.add_argument("--test", type=float,
                        help=f"with `golden split`: the share kept aside for the test part "
                             f"(default {DEFAULT_TEST}); --seed picks another split")


def check_split_options(args):
    """Stop with a clear message when --test is given without `golden split`."""
    if args.test is not None and args.action != "split":
        raise SystemExit("rag-titan golden: --test goes with rag-titan golden split FILE")


def split_paths(path):
    """The tune and test files next to a golden file: golden.tune.json, golden.test.json."""
    path = Path(path)
    return path.with_name(f"{path.stem}.tune.json"), path.with_name(f"{path.stem}.test.json")


def run_split(args):
    """Split the golden file and write both parts."""
    if not args.file:
        raise SystemExit("rag-titan golden split: give the golden file, for example "
                         "rag-titan golden split golden.json")
    others = [name for name, key in NOT_WITH_SPLIT if getattr(args, key, None)]
    if others:
        raise SystemExit(f"rag-titan golden split: drop {', '.join(others)}")
    tune_path, test_path = split_paths(args.file)
    there = [str(path) for path in (tune_path, test_path) if path.exists()]
    if there and not args.force:
        verb = "exists" if len(there) == 1 else "exist"
        raise SystemExit(f"rag-titan golden split: {' and '.join(there)} already {verb}; add "
                         "--force to replace them")
    share = DEFAULT_TEST if args.test is None else args.test
    try:
        records = load_golden(args.file)
        split = split_golden(records, test=share, seed=args.seed)
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"rag-titan golden split: {error}")
    for path, part in ((tune_path, split["tune"]), (test_path, split["test"])):
        path.write_text(json.dumps(part, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\n".join(split_lines(split, args.file, tune_path, test_path, len(records))))


def split_lines(split, path, tune_path, test_path, total):
    """
    What the split did, as lines of text.

    Args:
        split: split_golden()'s result.
        path: the golden file.
        tune_path: the tune file written.
        test_path: the test file written.
        total: how many questions the golden file has.
    """
    count = split["critical"]
    both = "" if not count else (", with the critical one in both" if count == 1 else
                                 f", with the {count} critical ones in both")
    lines = [f"Split {path} ({total} questions){both}:",
             f"  {tune_path}  {len(split['tune'])} questions: tune your settings on these",
             f"  {test_path}  {len(split['test'])} questions: score on these once, at the end"]
    shown = ", ".join(f"{name} {counts['tune']}/{counts['test']}"
                      for name, counts in split["by_type"].items())
    lines.append(f"  by type (tune/test): {shown}")
    if split["groups"]:
        lines.append(f"  {split['groups']} groups of questions share evidence or wording and "
                     "stayed on one side")
    lines.append(f"Then: rag-titan evaluate --files docs/ --golden {test_path}")
    return lines
