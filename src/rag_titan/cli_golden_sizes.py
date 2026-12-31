"""
`rag-titan golden sizes FILE --files docs/`: label how big each question's evidence is.

    rag-titan golden sizes golden.json --files docs/

Every answerable question with expected_evidence gets "evidence_size": short (one sentence),
long (several sentences, a list, a table) or crossing (over a blank line or a heading). Code
only, no model. A report sliced by evidence_size then shows where the chunker cuts evidence, and
`golden score` counts the sizes. The generator labels new sets itself. See
evaluation/golden_sizes.py.
"""

from rag_titan.evaluation.adapters.documents import DocumentSource
from rag_titan.evaluation.golden_sizes import label_sizes

# options of other actions that `golden sizes` does not take: (option, args attribute)
NOT_WITH_SIZES = [("--questions", "questions"), ("--size", "size"), ("--verify", "verify"),
                  ("--judge", "judge"), ("--brief", "brief")]


def run_sizes(args):
    """Label the evidence size of every question of the golden file and print the counts."""
    if not args.file:
        raise SystemExit("rag-titan golden sizes: give the golden file, for example "
                         "rag-titan golden sizes golden.json --files docs/")
    others = [name for name, key in NOT_WITH_SIZES if getattr(args, key, None)]
    if others:
        raise SystemExit(f"rag-titan golden sizes: drop {', '.join(others)}")
    if not args.files:
        raise SystemExit("rag-titan golden sizes: give --files, the documents the questions "
                         "quote")
    try:
        documents = DocumentSource(args.files, None).documents_for(set())
        counts = label_sizes(args.file, documents)
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"rag-titan golden sizes: {error}")
    print("\n".join(sizes_lines(counts, args.file)))


def sizes_lines(counts, path):
    """
    The counts of a run as lines of text.

    Args:
        counts: label_sizes()'s result.
        path: the golden file that was labelled.
    """
    sized = counts["short"] + counts["long"] + counts["crossing"]
    lines = [f"golden sizes: evidence of {sized} {'question' if sized == 1 else 'questions'}: "
             f"{counts['short']} short, {counts['long']} long, {counts['crossing']} crossing"
             + (f"; {counts['none']} without evidence that can be placed" if counts["none"]
                else "") + f". Saved: {path}"]
    if sized and not counts["long"] + counts["crossing"]:
        lines.append("Every evidence is short, which any chunker keeps whole: add questions "
                     "whose evidence is a list, a table or two paragraphs.")
    return lines
