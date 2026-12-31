"""Tests for accepting suggested answer keys in a review, and the reviewer's name and date."""

import json

import pytest

from rag_titan.evaluation import load_golden
from rag_titan.evaluation.generate.review import review_golden
from rag_titan.evaluation.generate.review_files import human_checked, reviewer_name, today
from rag_titan.evaluation.generate.review_keys import accept_keys, prune_keys
from rag_titan.evaluation.generate.review_screen import screen
from rag_titan.evaluation.stages.answer_keys import answer_key_problems
from rag_titan.evaluation.trust import judge_passed, record_fingerprint

SUGGESTED = {"fact_variants": {"24 hours": ["one day", "a day"]},
             "forbidden_claims": ["48 hours"], "model": "fake", "prompt": "suggest-1"}


def record(**extra):
    """A golden question with suggested answer keys, with the given changes."""
    base = {"id": "g1", "question": "How soon must a lost laptop be reported?",
            "expected_answer": "Within 24 hours.", "required_facts": ["24 hours"],
            "validated": False, "validation": {"method": "auto", "confidence": 0.95},
            "suggested": SUGGESTED}
    base.update(extra)
    return base


def judged():
    """A validated record the judge passed, with suggestions waiting."""
    base = record(validated=True)
    base["validation"] = {"method": "human", "judge": {"status": "pass",
                                                       "record": record_fingerprint(base)}}
    return base


def typing(*lines):
    """An ask() that types the lines in order, then Ctrl-D."""
    queue = list(lines)

    def ask(prompt):
        if not queue:
            raise EOFError
        return queue.pop(0)
    return ask


def run(tmp_path, records, *lines, by=None):
    """Review the records with the typed lines; return (result, {id: record}, screen text)."""
    path = tmp_path / "golden.json"
    path.write_text(json.dumps(records), encoding="utf-8")
    shown = []
    result = review_golden(path, ask=typing(*lines), show=shown.append, by=by)
    return result, {item["id"]: item for item in load_golden(path)}, "\n".join(shown)


def test_correct_then_accept_all_signs_both_decisions(tmp_path):
    result, saved, text = run(tmp_path, [record()], "c", "a", by="Asha")
    kept = saved["g1"]
    assert kept["fact_variants"] == {"24 hours": ["one day", "a day"]}
    assert kept["forbidden_claims"] == ["48 hours"] and "suggested" not in kept
    assert kept["validation"]["by"] == "Asha" and kept["validation"]["at"] == today()
    assert kept["validation"]["answer_keys"] == {"accepted": 3, "declined": 0, "at": today(),
                                                 "by": "Asha"}
    assert result["correct"] == 1 and result["keys"] == 1 and result["left"] == 0
    assert "'24 hours' may also be written 'one day'" in text
    assert "a right answer never says '48 hours'" in text


def test_pick_keeps_only_the_yes_items(tmp_path):
    _, saved, _ = run(tmp_path, [record()], "c", "p", "y", "n", "y")
    kept = saved["g1"]
    assert kept["fact_variants"] == {"24 hours": ["one day"]}
    assert kept["forbidden_claims"] == ["48 hours"]
    assert kept["validation"]["answer_keys"]["declined"] == 1
    assert "by" not in kept["validation"]["answer_keys"]


def test_none_drops_the_suggestions_and_later_keeps_them(tmp_path):
    _, saved, _ = run(tmp_path, [record()], "c", "n")
    assert "suggested" not in saved["g1"] and "fact_variants" not in saved["g1"]
    assert saved["g1"]["validation"]["answer_keys"]["declined"] == 3

    two = [record(), record(id="g2", question="When reported?")]
    result, saved, _ = run(tmp_path, two, "c", "s", "c", "a")
    assert saved["g1"]["validated"] is True and saved["g1"]["suggested"] == SUGGESTED
    assert saved["g2"]["forbidden_claims"] == ["48 hours"]     # later goes on to the next
    assert result["left"] == 1                              # g1's suggestions still wait


def test_a_validated_record_is_asked_about_its_suggestions_only(tmp_path):
    result, saved, text = run(tmp_path, [judged()], "a")
    kept = saved["g1"]
    assert result["keys"] == 1 and result["correct"] == 0
    assert "(c) correct" not in text and kept["forbidden_claims"] == ["48 hours"]
    # the keys are not what the judge checks: its verdict still holds
    assert judge_passed(kept) and kept["validation"]["judge"]["status"] == "pass"


def test_a_skipped_question_keeps_its_suggestions_unasked(tmp_path):
    result, saved, _ = run(tmp_path, [record()], "s", "a")
    assert saved["g1"]["suggested"] == SUGGESTED and result["keys"] == 0


def test_wrong_and_quit_never_ask_about_the_keys(tmp_path):
    done = {"id": "g0", "question": "Checked?", "expected_answer": "Yes.", "validated": True}
    result, saved, _ = run(tmp_path, [done, record()], "w", "bad question")
    assert list(saved) == ["g0"] and result["wrong"] == 1 and result["keys"] == 0
    result, saved, _ = run(tmp_path, [record(), record(id="g2", question="When reported?")],
                           "c", "q")
    assert saved["g1"]["validated"] is True and "suggested" in saved["g1"]
    assert "suggested" in saved["g2"] and result["keys"] == 0


def test_an_edit_drops_the_keys_of_a_fact_that_is_gone(tmp_path):
    keyed = record(fact_variants={"24 hours": ["one day"]}, forbidden_claims=["a week"])
    _, saved, _ = run(tmp_path, [keyed], "e", "Report it within a day.", "a day", "s")
    kept = saved["g1"]
    assert kept["required_facts"] == ["a day"] and "fact_variants" not in kept
    assert kept["forbidden_claims"] == ["a week"] and "suggested" in kept   # decided later
    assert answer_key_problems(kept) == []          # and the file loads: no orphan variant


def test_prune_drops_a_claim_the_answer_now_holds():
    pruned = prune_keys(record(forbidden_claims=["24 hours", "48 hours"],
                               fact_variants={"24 hours": []}))
    assert pruned["forbidden_claims"] == ["48 hours"] and "fact_variants" not in pruned


def test_accepting_a_variant_of_an_edited_fact_drops_it():
    stale = accept_keys(record(required_facts=["one day"], expected_answer="One day."),
                        {"fact_variants": {"24 hours": ["a day"]}, "forbidden_claims": []})
    assert "fact_variants" not in stale and "suggested" not in stale


def test_the_screen_shows_keys_and_suggestions():
    text = screen(record(fact_variants={"24 hours": ["one day"]}, forbidden_claims=["a week"]),
                  1, 1)
    assert "  Also as:  24 hours = one day" in text and "  Never:    a week" in text
    assert "Suggested answer keys" in text
    assert "Suggested" not in screen(record(suggested={"model": "fake"}), 1, 1)


def test_the_reviewer_name_comes_from_the_option_or_the_variable(monkeypatch):
    monkeypatch.delenv("RAG_TITAN_REVIEWER", raising=False)
    assert reviewer_name(None) is None and reviewer_name("  ") is None
    assert reviewer_name(" Asha ") == "Asha"
    monkeypatch.setenv("RAG_TITAN_REVIEWER", "Ravi")
    assert reviewer_name(None) == "Ravi" and reviewer_name("Asha") == "Asha"
    for bad in ("a" * 81, "Asha\nRavi"):
        with pytest.raises(ValueError, match="one line of at most 80"):
            reviewer_name(bad)


def test_a_decision_without_a_name_keeps_only_the_date():
    checked = human_checked(record())
    assert checked["validation"]["at"] == today() and "by" not in checked["validation"]
    assert human_checked(record(), by="Asha")["validation"]["by"] == "Asha"
