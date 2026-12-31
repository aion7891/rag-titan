"""
`rag-titan golden suggest FILE`: a model suggests answer keys; a person accepts them in review.

    rag-titan golden suggest golden.json                          # gemma4:latest on Ollama
    rag-titan golden suggest golden.json --judge-model qwen3:4b
    rag-titan golden suggest golden.json --ids g-0003 g-0007 --force    # ask again
    rag-titan golden review golden.json --by "Asha"               # accept all, some or none

For each answerable question, the model suggests other wordings of its required facts ("one
day" for "24 hours") and claims only a wrong answer makes ("48 hours"). Code checks them and
keeps them as "suggested": no score uses them until a person accepts them. The model is the
judge's (--judge-provider, --judge-model). See evaluation/generate/suggest.py.
"""

from rag_titan.config import get_settings
from rag_titan.evaluation.generate.review_files import load_records
from rag_titan.evaluation.generate.suggest import chosen_records, suggest_keys
from rag_titan.evaluation.judge.models import is_cloud, role_models

# options of other actions that `golden suggest` does not take: (option, args attribute)
NOT_WITH_SUGGEST = [("--questions", "questions"), ("--files", "files"), ("--size", "size"),
                    ("--verify", "verify"), ("--judge", "judge"), ("--only", "only"),
                    ("--check", "check"), ("--brief", "brief"),
                    ("--reviewer-provider", "reviewer_provider"),
                    ("--reviewer-model", "reviewer_model"),
                    ("--adjudicator-provider", "adjudicator_provider"),
                    ("--adjudicator-model", "adjudicator_model")]


def run_suggest(args):
    """Ask the model for answer keys of the golden file and say how to accept them."""
    if not args.file:
        raise SystemExit("rag-titan golden suggest: give the golden file, for example "
                         "rag-titan golden suggest golden.json")
    others = [name for name, key in NOT_WITH_SUGGEST if getattr(args, key, None)]
    if others:
        raise SystemExit(f"rag-titan golden suggest: drop {', '.join(others)}")
    try:
        llm = role_models(get_settings(), {
            "judge": (args.judge_provider, args.judge_model)})["judge"]
        waiting = len(chosen_records(load_records(args.file), args.ids, args.force))
        if is_cloud(llm) and waiting:
            print(f"golden suggest: {llm.model} runs on another computer: the question, answer "
                  f"and evidence of up to {waiting} questions are sent to it.")
        result = suggest_keys(args.file, llm, workspace=args.workspace,
                              max_calls=args.max_calls, ids=args.ids, force=args.force)
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"rag-titan golden suggest: {error}")
    print("\n".join(suggest_lines(result)))
    if result["stopped"]:
        raise SystemExit(f"rag-titan golden suggest: stopped before the end: "
                         f"{result['stopped']}; run the same command again to go on")


def suggest_lines(result):
    """
    What a run did, in a few lines.

    Args:
        result: suggest_keys()'s result.
    """
    if not result["asked"]:
        return ["golden suggest: no question to ask about (questions that have suggestions or "
                "answer keys are left out; --force asks again)."]
    lines = [f"golden suggest: answer keys suggested for {result['suggested']} of "
             f"{result['asked']} {_questions(result['asked'])} ({result['nothing']} with "
             f"nothing that passed the checks, {result['unusable']} unusable "
             f"{'reply' if result['unusable'] == 1 else 'replies'})."]
    if result["suggested"]:
        lines.append(f"Accept them, all, some or none: rag-titan golden review {result['path']}")
    return lines


def _questions(count):
    """ "question" or "questions"."""
    return "question" if count == 1 else "questions"
