"""Tests for `golden distractors`: look-alikes the checking model confirms do not answer."""

import json
import re

import pytest

from rag_titan.evaluation import load_golden
from rag_titan.evaluation.generate.distractors import (
    CHECKED_KEY,
    find_distractors,
    new_spans,
    placed_record,
)
from rag_titan.evaluation.runtime import ModelUnavailable
from rag_titan.evaluation.verify.prompts import (
    ALTERNATIVES,
    ALTERNATIVES_JSON,
    CANNOT,
    ROUND_TRIP,
)
from rag_titan.llm import FunctionLLM

DOCS = {"laptop.md": "A lost laptop must be reported within 24 hours to the help desk.",
        "copy.md": "Report a lost laptop to the help desk within 24 hours of the loss.",
        "phone.md": "A lost phone must be reported to the help desk within 48 hours.",
        "badge.md": "A lost badge must be reported to the help desk within 7 days.",
        "canteen.md": "The canteen opens at noon and serves soup every day."}
QUOTE = DOCS["laptop.md"]


def records():
    """An answerable question quoting laptop.md, one without an answer, one unanswerable."""
    return [{"id": "g1", "question": "How soon must a lost laptop be reported to the help desk?",
             "expected_answer": "Within 24 hours.", "required_facts": ["24 hours"],
             "expected_evidence": [QUOTE]},
            {"id": "g2", "question": "Who reports a lost laptop?", "expected_evidence": [QUOTE]},
            {"id": "g3", "question": "What is the wifi password?", "answerable": False,
             "expected_answer": "", "expected_evidence": []}]


def golden(tmp_path, items=None):
    path = tmp_path / "golden.json"
    path.write_text(json.dumps(items or records()), encoding="utf-8")
    return path


def checker(calls=None, judgement=None):
    """A scripted verifier: laptop passages answer, other "lost" passages are only related."""
    def reply(messages):
        system, user = messages[0]["content"], messages[-1]["content"]
        if calls is not None:
            calls.append(system)
        if system == ALTERNATIVES["text"]:
            if judgement is not None:
                return judgement
            shown = dict(re.findall(r"\[(\d+)\] (.*?)(?=\n\n|\Z)", user, re.S))
            assert QUOTE not in shown.values()           # its own passage is not asked
            return json.dumps({
                "answers": [{"passage": int(n), "quote": text.strip()}
                            for n, text in shown.items() if "laptop" in text],
                "related": [int(n) for n, text in shown.items()
                            if "lost" in text and "laptop" not in text]})
        if system == ALTERNATIVES_JSON["text"]:
            return "still no idea"                       # a reply in words stays unusable
        if system == ROUND_TRIP["text"]:
            return "Within 24 hours." if "24 hours" in user else CANNOT
        raise AssertionError(f"unexpected prompt: {system[:40]}")
    return FunctionLLM(reply, model="fake")


def run(path, llm=None, **options):
    return find_distractors(path, DOCS, llm or checker(), workspace=None, **options)


def test_only_passages_that_do_not_answer_are_kept(tmp_path):
    path = golden(tmp_path)
    result = run(path)
    assert {key: result[key] for key in ("asked", "found", "nothing", "answering", "unplaced",
                                         "stopped")} == {"asked": 1, "found": 1, "nothing": 0,
                                                         "answering": 1, "unplaced": 0,
                                                         "stopped": False}
    first, second, third = load_golden(path)
    assert sorted(item["doc_id"] for item in first["related_evidence"]) == ["badge.md",
                                                                           "phone.md"]
    assert first[CHECKED_KEY] == {"model": "fake", "prompt": ALTERNATIVES["version"]}
    assert "alternative_evidence" not in first           # an answering copy is counted only
    assert "related_evidence" not in second and "related_evidence" not in third
    assert (tmp_path / "golden.original.json").exists()


def test_a_checked_question_is_asked_again_only_with_force_and_never_twice(tmp_path):
    path = golden(tmp_path)
    run(path)
    calls = []
    assert run(path, checker(calls))["asked"] == 0 and calls == []
    again = run(path, checker(calls), force=True)
    assert again["asked"] == 1 and again["nothing"] == 1        # the same ones are not added
    assert len(load_golden(path)[0]["related_evidence"]) == 2


def test_at_most_three_distractors_and_none_over_the_evidence(tmp_path):
    many = {**DOCS, **{f"lost{n}.md": f"A lost item number {n} goes to the desk." for n in
                       range(5)}}
    path = golden(tmp_path)
    find_distractors(path, many, checker(), workspace=None)
    assert len(load_golden(path)[0]["related_evidence"]) == 3
    record = placed_record(records()[0], DOCS)
    assert record["expected_evidence"] == [{"doc_id": "laptop.md", "start": 0,
                                            "end": len(QUOTE), "quote": QUOTE}]
    inside = {"doc_id": "laptop.md", "start": 5, "end": 9}
    other = {"doc_id": "phone.md", "start": 0, "end": 9, "quote": "x"}
    assert new_spans(record, [inside, other, other]) == [{"doc_id": "phone.md", "start": 0,
                                                          "end": 9}]


def test_the_next_paragraph_of_the_same_page_is_a_candidate(tmp_path):
    filler = " Ask the help desk on the second floor if anything about this rule is unclear."
    laptop = "A lost laptop must be reported to the help desk within 24 hours." + filler * 3
    phone = "A lost phone must be reported to the help desk within 48 hours." + filler * 3
    page = {"devices.md": f"{laptop}\n\n{phone}"}
    item = {**records()[0], "expected_evidence": [laptop.split(" Ask")[0]]}
    path = golden(tmp_path, [item])
    find_distractors(path, page, checker(), workspace=None)
    found = load_golden(path)[0]["related_evidence"]
    assert [page["devices.md"][span["start"]:span["end"]] for span in found] == [phone]


def test_evidence_not_in_the_documents_is_skipped_without_a_call(tmp_path):
    item = {**records()[0], "expected_evidence": ["This sentence is in no document."]}
    calls = []
    result = run(golden(tmp_path, [item]), checker(calls))
    assert result["unplaced"] == 1 and result["asked"] == 0 and calls == []


def test_an_unusable_reply_is_counted_and_asked_again_next_time(tmp_path):
    path = golden(tmp_path)
    result = run(path, checker(judgement="no idea, sorry"))
    assert result["unusable"] == 1 and result["found"] == 0
    assert CHECKED_KEY not in load_golden(path)[0]
    assert run(path)["found"] == 1


def test_a_model_outage_or_the_call_limit_stops_cleanly(tmp_path):
    path = golden(tmp_path)

    def down(messages):
        raise ModelUnavailable("Ollama is not running")
    stopped = run(path, FunctionLLM(down, model="fake"))
    assert "Ollama is not running" in stopped["stopped"] and stopped["asked"] == 0
    limited = run(path, max_calls=0)
    assert "max_calls" in limited["stopped"]
    assert CHECKED_KEY not in load_golden(path)[0]


def test_ids_and_documents_are_checked(tmp_path):
    path = golden(tmp_path)
    with pytest.raises(ValueError, match="'g9'"):
        run(path, ids=["g9"])
    assert run(path, ids=["g2"])["asked"] == 0             # g2 has no expected answer
    with pytest.raises(ValueError, match="documents"):
        find_distractors(path, {}, checker(), workspace=None)
