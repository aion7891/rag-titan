"""Check 4 inside a whole run: conflicts reach the review queue, the quality numbers and notes."""

import json
import re

from generate_fakes import DOCUMENTS, sentences, verifier_reply, writer_reply

from rag_titan.evaluation import check_golden, generate_golden, golden_from_questions
from rag_titan.evaluation.verify.prompts import ALTERNATIVES
from rag_titan.llm import FunctionLLM


def contradicting(messages):
    """A checker that calls every other passage an answer: each answers differently, a conflict."""
    if messages[0]["content"] == ALTERNATIVES["text"]:
        shown = re.findall(r"\[(\d+)\] (.*?)(?=\n\n\[|\n\nReply|\Z)", messages[-1]["content"], re.S)
        return json.dumps({"answers": [{"passage": int(n), "quote": sentences(text)[0]}
                                       for n, text in shown], "related": []})
    return verifier_reply(messages)


def run(tmp_path, **options):
    """A run of 4 natural questions (no style rewrites: they only copy accepted questions)."""
    return generate_golden(documents=DOCUMENTS, size=4, llm=FunctionLLM(writer_reply, model="w"),
                           verifier=FunctionLLM(contradicting, model="checker"),
                           output=tmp_path / "golden.json", workspace=tmp_path / "ws",
                           styles=None, show=False, **options)


def test_conflicts_wait_for_review_with_their_evidence_and_a_note(tmp_path):
    result = run(tmp_path, include_review=True)
    quality = result["quality"]
    assert quality["conflicts"] > 0 and quality["review"] >= quality["conflicts"]
    assert "conflicts (waiting for review)" in result["summary"]
    conflicted = [r for r in result["review"] if r.get("conflicting_evidence")]
    assert conflicted and not [r for r in result["questions"] if r.get("conflicting_evidence")]
    assert check_golden(conflicted, DOCUMENTS)["problems"] == []
    lines = (tmp_path / "golden.candidates.jsonl").read_text(encoding="utf-8").splitlines()
    notes = [json.loads(line).get("note") or "" for line in lines]
    assert any(note.startswith("conflict: ") for note in notes)


def test_your_question_with_a_conflict_is_kept_for_review_with_the_note(tmp_path):
    result = golden_from_questions(["How much is the daily meal allowance for every traveller?"],
                                   documents=DOCUMENTS, llm=FunctionLLM(writer_reply, model="w"),
                                   verifier=FunctionLLM(contradicting, model="checker"),
                                   output=tmp_path / "mine.json", workspace=tmp_path / "ws",
                                   show=False)
    assert "review: conflict: " in result["summary"]
