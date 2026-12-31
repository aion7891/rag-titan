"""
`rag-titan golden distractors FILE --files docs/`: add look-alikes that do not answer.

    rag-titan golden distractors golden.json --files docs/            # gemma4:latest on Ollama
    rag-titan golden distractors golden.json --files docs/ --judge-model qwen3:4b
    rag-titan golden distractors golden.json --files docs/ --ids g-0003 --force   # ask again

For each answerable question, keyword search finds the passages closest to it that do not hold
its evidence; the judge's model (--judge-provider, --judge-model) keeps only those that do NOT
answer it, as "related_evidence". `rag-titan evaluate` then scores gold_above_distractors: did
retrieval and the reranker put the right chunk above every look-alike? See
evaluation/generate/distractors.py.
"""

from rag_titan.config import get_settings
from rag_titan.evaluation.adapters.documents import DocumentSource
from rag_titan.evaluation.generate.distractors import distractor_records, find_distractors
from rag_titan.evaluation.generate.review_files import load_records
from rag_titan.evaluation.judge.models import is_cloud, role_models

# options of other actions that `golden distractors` does not take: (option, args attribute)
NOT_WITH_DISTRACTORS = [("--questions", "questions"), ("--size", "size"),
                        ("--verify", "verify"), ("--judge", "judge"), ("--only", "only"),
                        ("--check", "check"), ("--brief", "brief"),
                        ("--reviewer-provider", "reviewer_provider"),
                        ("--reviewer-model", "reviewer_model"),
                        ("--adjudicator-provider", "adjudicator_provider"),
                        ("--adjudicator-model", "adjudicator_model")]


def run_distractors(args):
    """Add checked distractors to the golden file and say what the score will show."""
    if not args.file:
        raise SystemExit("rag-titan golden distractors: give the golden file, for example "
                         "rag-titan golden distractors golden.json --files docs/")
    others = [name for name, key in NOT_WITH_DISTRACTORS if getattr(args, key, None)]
    if others:
        raise SystemExit(f"rag-titan golden distractors: drop {', '.join(others)}")
    if not args.files:
        raise SystemExit("rag-titan golden distractors: give --files, the documents the "
                         "questions quote")
    try:
        documents = DocumentSource(args.files, None).documents_for(set())
        llm = role_models(get_settings(), {
            "judge": (args.judge_provider, args.judge_model)})["judge"]
        waiting = len(distractor_records(load_records(args.file), args.ids, args.force))
        if is_cloud(llm) and waiting:
            print(f"golden distractors: {llm.model} runs on another computer: the question, "
                  f"answer and nearby passages of up to {waiting} questions are sent to it.")
        result = find_distractors(args.file, documents, llm, workspace=args.workspace,
                                  max_calls=args.max_calls, ids=args.ids, force=args.force)
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"rag-titan golden distractors: {error}")
    print("\n".join(distractors_lines(result)))
    if result["stopped"]:
        raise SystemExit(f"rag-titan golden distractors: stopped before the end: "
                         f"{result['stopped']}; run the same command again to go on")


def distractors_lines(result):
    """
    What a run did, in a few lines.

    Args:
        result: find_distractors()'s result.
    """
    if not result["asked"] and not result["unplaced"]:
        return ["golden distractors: no question to check (questions checked already are "
                "left out; --force asks again)."]
    asked = result["asked"]
    lines = [f"golden distractors: distractors added to {result['found']} of {asked} "
             f"{'question' if asked == 1 else 'questions'} ({result['nothing']} with none "
             f"found, {result['unusable']} unusable "
             f"{'reply' if result['unusable'] == 1 else 'replies'}). Saved: {result['path']}"]
    if result["unplaced"]:
        lines.append(f"{result['unplaced']} skipped: their evidence is not in --files.")
    if result["answering"]:
        one = result["answering"] == 1
        lines.append(f"{result['answering']} other {'passage seems' if one else 'passages seem'} "
                     "to answer too (not saved); "
                     "check those questions: they may need alternative_evidence.")
    if result["found"]:
        lines.append(f"Score them: rag-titan evaluate --golden {result['path']} --files ... "
                     "shows gold_above_distractors for retrieval (and reranking).")
    return lines
