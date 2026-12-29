"""
`rag-titan golden brief`: write the brief that tells rag-titan what you want to test.

    rag-titan golden brief                       # golden-brief.md with the default brief
    rag-titan golden brief --files docs/         # + the headings of your documents under Focus
    rag-titan golden brief my-brief.md --force   # another file, replacing an old one
    rag-titan golden brief --show                # print the default brief

Then: rag-titan golden --files docs/ --size 50 --brief golden-brief.md
See evaluation/brief.py for what each section does.
"""

from rag_titan.evaluation.adapters.documents import DocumentSource
from rag_titan.evaluation.brief_template import brief_text, write_brief_file

DEFAULT_FILE = "golden-brief.md"


def add_brief_options(golden):
    """Describe the options that go with briefs."""
    golden.add_argument("--brief", help="with --size or `golden judge`: a brief file "
                                        "(rag-titan golden brief writes one) saying what to "
                                        "test")
    golden.add_argument("--show", action="store_true",
                        help="with `golden brief`: print the brief instead of writing it")


def run_brief(args):
    """Write the brief file (or print it with --show) and say what to do next."""
    if args.questions or args.size is not None or args.verify or args.brief:
        raise SystemExit("rag-titan golden brief: takes a file name, --files, --show and "
                         "--force only")
    try:
        texts = DocumentSource(args.files, None).documents_for(set()) if args.files else None
        if args.show:
            print(brief_text(texts), end="")
            return
        path = write_brief_file(args.file or DEFAULT_FILE, texts, force=args.force)
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"rag-titan golden brief: {error}")
    listed = f", with the headings of {len(texts)} documents under Focus" if texts else ""
    print(f"Wrote {path}: the default brief{listed}.")
    print("Edit it (only what you change is used), then: rag-titan golden --files docs/ "
          f"--size 50 --brief {path}")
