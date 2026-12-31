"""Tests for suggested answer keys: the code checks, the run, the cache and the stops."""

import json

import pytest

from rag_titan.evaluation import load_golden
from rag_titan.evaluation.generate.suggest import SUGGEST, suggest_keys, suggest_message
from rag_titan.evaluation.generate.suggest_checks import checked_suggestion
from rag_titan.evaluation.golden import GOLD_KEYS
from rag_titan.evaluation.runtime import ModelUnavailable
from rag_titan.llm import FunctionLLM

QUOTE = "A lost laptop must be reported within 24 hours."


def record(**extra):
    """A golden question about reporting a lost laptop, with the given changes."""
    base = {"id": "g1", "question": "How soon must a lost laptop be reported?",
            "expected_answer": "Within 24 hours.", "expected_evidence": [QUOTE],
            "required_facts": ["24 hours"]}
    base.update(extra)
    return base


def check(variants=None, claims=None, **extra):
    """The checked suggestion of a reply with these variants and claims."""
    return checked_suggestion(record(**extra), {"variants": variants or {},
                                                "forbidden_claims": claims or []})


def test_a_variant_must_belong_to_a_fact_and_keep_its_numbers():
    got = check({"24 HOURS": ["one day", "48 hours", "24 hours", " one day ", "a day"],
                 "48 hours": ["two days"]})
    assert got == {"fact_variants": {"24 hours": ["one day", "a day"]}}
    assert check({"24 hours": ["within 24 hours of the loss"]}) == {
        "fact_variants": {"24 hours": ["within 24 hours of the loss"]}}


def test_variants_are_short_new_and_at_most_three():
    many = ["one day", "a day", "twenty-four hours", "a full day", "one whole day"]
    assert check({"24 hours": many})["fact_variants"]["24 hours"] == many[:3]
    long = " ".join(["word"] * 13)
    assert check({"24 hours": [long, "", 24, "one\nday"]}) == {}
    have = {"24 hours": ["one day"]}
    assert check({"24 hours": ["One day", "a day"]}, fact_variants=have) == {
        "fact_variants": {"24 hours": ["a day"]}}


def test_a_claim_must_be_specific_and_only_in_a_wrong_answer():
    claims = ["48 hours", "never", "72", "within 24 hours", "lost laptop", "one day",
              "no need to report", "48 HOURS"]
    got = check({"24 hours": ["one day"]}, claims)
    assert got["forbidden_claims"] == ["48 hours", "72", "no need to report"]
    assert check(claims=["48 hours"], forbidden_claims=["48 hours"]) == {}
    assert len(check(claims=["1 hour", "2 hours", "3 hours", "4 hours"])["forbidden_claims"]) == 3


def test_a_reply_of_the_wrong_shape_gives_nothing():
    assert checked_suggestion(record(), {"variants": ["one day"], "forbidden_claims": "x y"}) == {}


def test_the_message_holds_the_question_answer_facts_and_quotes():
    span = {"doc_id": "it.md", "start": 0, "end": 5, "quote": "Lost."}
    text = suggest_message(record(expected_evidence=[QUOTE, span]))
    assert text.splitlines() == ["Question: How soon must a lost laptop be reported?",
                                 "Right answer: Within 24 hours.", "Required facts: ['24 hours']",
                                 f"Evidence: {QUOTE}", "Evidence: Lost."]


REPLY = json.dumps({"variants": {"24 hours": ["one day"]}, "forbidden_claims": ["48 hours"]})


def golden(tmp_path, records=None):
    """Write a golden file and return its path."""
    path = tmp_path / "golden.json"
    path.write_text(json.dumps(records or [
        record(), record(id="g2", question="When is a lost laptop reported?"),
        record(id="g3", answerable=False, expected_answer=None, expected_evidence=None,
               required_facts=None),
        record(id="g4", forbidden_claims=["a week"])]), encoding="utf-8")
    return path


def model(replies=None, seen=None):
    """A fake model: the replies in turn (then REPLY), keeping each message it reads."""
    replies = list(replies or [])

    def reply(messages):
        if seen is not None:
            seen.append(messages[-1]["content"])
        return replies.pop(0) if replies else REPLY
    return FunctionLLM(reply, model="fake")


def test_suggestions_are_saved_aside_and_no_metric_reads_them(tmp_path):
    path = golden(tmp_path)
    result = suggest_keys(path, model(), workspace=None)
    assert result == {"asked": 2, "suggested": 2, "nothing": 0, "unusable": 0,
                      "stopped": False, "path": str(path)}
    saved = {item["id"]: item for item in load_golden(path)}
    assert saved["g1"]["suggested"] == {"fact_variants": {"24 hours": ["one day"]},
                                        "forbidden_claims": ["48 hours"], "model": "fake",
                                        "prompt": SUGGEST["version"]}
    assert "suggested" not in saved["g3"] and "suggested" not in saved["g4"]
    assert "fact_variants" not in saved["g1"] and "suggested" not in GOLD_KEYS
    assert (tmp_path / "golden.original.json").exists()


def test_ids_force_and_an_unknown_id(tmp_path):
    path = golden(tmp_path)
    seen = []
    result = suggest_keys(path, model(seen=seen), workspace=None, ids=["g4"], force=True)
    assert result["asked"] == 1 and "Question: How soon" in seen[0]
    assert suggest_keys(path, model(), workspace=None, ids=["g4"])["asked"] == 0
    with pytest.raises(ValueError, match="No question with the id 'g9'"):
        suggest_keys(path, model(), workspace=None, ids=["g9"])


def test_an_unusable_reply_and_a_reply_with_nothing_are_counted(tmp_path):
    path = golden(tmp_path)
    nothing = json.dumps({"variants": {}, "forbidden_claims": ["within 24 hours"]})
    result = suggest_keys(path, model(["no json", "still none", nothing]), workspace=None)
    assert (result["unusable"], result["nothing"], result["suggested"]) == (1, 1, 0)
    assert all("suggested" not in item for item in load_golden(path))


def test_force_replaces_old_suggestions_with_nothing(tmp_path):
    path = golden(tmp_path)
    suggest_keys(path, model(), workspace=None)
    nothing = json.dumps({"variants": {}, "forbidden_claims": []})
    suggest_keys(path, model([nothing, nothing]), workspace=None, force=True, ids=["g1"])
    assert "suggested" not in load_golden(path)[0]


def test_a_stop_saves_what_was_done_and_the_cache_goes_on(tmp_path):
    path = golden(tmp_path)
    workspace = tmp_path / "work"
    first = suggest_keys(path, model(), workspace=workspace, max_calls=1)
    assert first["stopped"].startswith("the limit of model calls") and first["suggested"] == 1
    seen = []
    second = suggest_keys(path, model(seen=seen), workspace=workspace)
    assert second["suggested"] == 1 and len(seen) == 1          # only g2 was asked

    seen = []
    again = suggest_keys(path, model(seen=seen), workspace=workspace, force=True, ids=["g1"])
    assert again["suggested"] == 1 and seen == []                  # the cached reply


def test_an_unavailable_model_stops_the_run_with_the_reason(tmp_path):
    def down(messages):
        raise ConnectionError("connection refused")
    result = suggest_keys(golden(tmp_path), FunctionLLM(down, model="fake"), workspace=None)
    assert "connection refused" in result["stopped"] and result["asked"] == 0
    assert issubclass(ModelUnavailable, RuntimeError)
