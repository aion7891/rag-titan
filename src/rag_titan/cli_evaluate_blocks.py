"""
`rag-titan evaluate --golden ... --blocks`: is the chunker keeping tables, lists and code whole?

    rag-titan evaluate --files docs/ --golden golden.json --blocks
    rag-titan evaluate --files docs/ --auto --blocks

The table rows, lists, code blocks and quotes of --files are found by code (see
evaluation/stages/blocks.py) and given to the chunking stage as structural_blocks: the report
gets "structural_integrity", the share no chunk boundary cuts. It is opt-in, so the scorecard of
a run without it stays the same. With --input, put "structural_blocks" in the data file.
"""

from rag_titan.evaluation.stages.blocks import block_counts, detect_blocks

# kind -> (one, many), for the line printed after the report
NAMES = {"table row": ("table row", "table rows"), "list": ("list", "lists"),
         "code": ("code block", "code blocks"), "quote": ("quote", "quotes")}


def add_blocks_option(evaluate):
    """Describe the --blocks option of `rag-titan evaluate`."""
    evaluate.add_argument("--blocks", action="store_true",
                          help="with --golden or --auto: find the tables, lists, code and "
                               "quotes of --files and score whether the chunker keeps them "
                               "whole (structural_integrity)")


def check_blocks_option(args):
    """Stop with a clear message when --blocks is given where no rag-titan chunker runs."""
    if not getattr(args, "blocks", False):
        return
    if args.input:
        raise SystemExit("rag-titan evaluate: --blocks finds the blocks of --files; with "
                         "--input, put \"structural_blocks\" in the data file")
    if args.runs or not (args.golden or args.auto):
        raise SystemExit("rag-titan evaluate: --blocks goes with --files and --golden (or "
                         "--auto): it scores rag-titan's own chunker")


def with_blocks(args, dataset):
    """
    The dataset with the detected structural blocks, when --blocks is given.

    Args:
        args: the parsed options.
        dataset: collect_dataset()'s result, with "documents".
    """
    if not getattr(args, "blocks", False):
        return dataset
    return {**dataset, "structural_blocks": detect_blocks(dataset["documents"])}


def blocks_lines(dataset, report):
    """
    The line that says how many blocks were found and how many stayed whole ([] without them).

    Args:
        dataset: the dataset the report was made from.
        report: the RAGEvaluator report.
    """
    if "structural_blocks" not in dataset:
        return []
    blocks = dataset["structural_blocks"]
    if not blocks:
        return ["Structural blocks: none found in --files (table rows, lists, code and quotes "
                "are found when they are written in Markdown)."]
    counts = ", ".join(f"{count} {NAMES[kind][count != 1]}"
                       for kind, count in block_counts(blocks).items() if count)
    kept = (report.get("chunking") or {}).get("structural_integrity")
    whole = f": {kept:.0%} kept whole by the chunker" if kept is not None else ""
    return [f"Structural blocks: {len(blocks)} found in --files ({counts}){whole}."]
