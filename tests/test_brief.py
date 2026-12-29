"""Tests for the brief: parsing it, what counts as a change, and the guidance each prompt gets."""

import pytest

from rag_titan.evaluation.brief import (
    MAX_WORDS,
    apply_brief,
    guidance,
    load_brief,
    parse_brief,
    without_section,
)
from rag_titan.evaluation.brief_template import DEFAULT_BRIEF, brief_text

EDITED = """# Golden set brief
<!-- a comment is never read -->

## Who asks
New employees, often non-native English speakers.

## Focus
- Expense claims
- Hotels

## Skip
* Appendix

## Out of scope
- salary and bonuses
- parking

## Something else
Ask about weekends too.
"""


def test_no_brief_and_the_default_brief_change_nothing():
    assert load_brief(None) is None
    assert load_brief(DEFAULT_BRIEF) is None
    assert load_brief(brief_text()) is None
    assert "{focus}" not in DEFAULT_BRIEF


def test_only_the_sections_that_differ_from_the_default_are_used():
    brief = load_brief(EDITED)
    assert brief["changed"] == {"who": "New employees, often non-native English speakers.",
                                "focus": ["Expense claims", "Hotels"], "skip": ["Appendix"],
                                "out_of_scope": ["salary and bonuses", "parking"]}
    assert brief["notes"] == "Something else: Ask about weekends too."


def test_the_default_text_reworded_only_in_case_or_spaces_is_no_change():
    text = DEFAULT_BRIEF.replace("## Who asks\nPeople", "## Who asks\n  people")
    assert load_brief(text) is None


def test_a_short_text_with_labels_works_like_a_file():
    brief = load_brief("Who asks: new staff. Focus: expense claims, hotels; flights. "
                       "Skip: the appendix.")
    assert brief["changed"] == {"who": "new staff.", "skip": ["the appendix"],
                                "focus": ["expense claims", "hotels", "flights"]}


def test_a_text_without_any_section_is_kept_as_notes():
    brief = load_brief("Mostly ask about money.")
    assert brief["changed"] == {} and brief["notes"] == "Mostly ask about money."
    assert guidance(brief, "write").endswith("- Notes: Mostly ask about money.")


def test_the_hash_follows_what_changed_and_nothing_else():
    first = load_brief(EDITED)
    assert load_brief(EDITED.replace("a comment", "another comment"))["hash"] == first["hash"]
    assert load_brief(EDITED.replace("parking", "canteen"))["hash"] != first["hash"]
    assert len(first["hash"]) == 16


def test_a_brief_file_is_read_and_a_missing_one_is_a_clear_error(tmp_path):
    path = tmp_path / "golden-brief.md"
    path.write_text(EDITED, encoding="utf-8")
    assert load_brief(str(path))["changed"]["skip"] == ["Appendix"]
    with pytest.raises(FileNotFoundError, match="rag-titan golden brief"):
        load_brief(str(tmp_path / "missing.md"))
    assert load_brief("Skip: archive/*.md")["changed"] == {"skip": ["archive/*.md"]}


def test_a_brief_that_is_too_long_or_not_text_is_refused():
    with pytest.raises(ValueError, match="words"):
        load_brief("Who asks: " + "staff " * (MAX_WORDS + 1))
    with pytest.raises(ValueError, match="file path or a text"):
        load_brief(["Who asks: staff"])


def test_each_prompt_gets_only_its_own_sections_after_the_rules():
    brief = load_brief(EDITED + "\n## Answers should\nQuote the policy number.\n")
    write = guidance(brief, "write")
    assert write.startswith("\n\nGuidance from the user") and "never changes the rules" in write
    assert "- Who asks: New employees" in write and "- Answers should: Quote" in write
    assert "- Notes:" in write
    paraphrase = guidance(brief, "paraphrase")
    assert "Who asks" in paraphrase and "Answers should" not in paraphrase
    assert "Notes" not in paraphrase
    assert "Focus" not in write and "Skip" not in write      # applied by code, not by models


def test_a_prompt_with_no_changed_section_gets_nothing():
    brief = load_brief("Answers should: quote the policy number.")
    assert guidance(brief, "near_miss") == "" and guidance(None, "write") == ""


def test_apply_brief_puts_guidance_topics_and_hash_into_the_context():
    brief = load_brief(EDITED)
    context = apply_brief({"provenance": {}}, brief)
    assert context["out_of_scope"] == ["salary and bonuses", "parking"]
    assert context["provenance"]["brief"] == brief["hash"]
    assert set(context["guidance"]) == {"write", "paraphrase", "near_miss", "out_of_scope"}
    assert apply_brief({"provenance": {}}, None) == {"provenance": {}}


def test_dropping_a_section_rehashes_and_dropping_the_last_gives_none():
    brief = load_brief(EDITED)
    left = without_section(brief, "focus")
    assert "focus" not in left["changed"] and left["hash"] != brief["hash"]
    assert without_section(load_brief("Focus: hotels"), "focus") is None


def test_parse_brief_returns_every_section_it_finds():
    sections, notes = parse_brief(DEFAULT_BRIEF)
    assert set(sections) == {"purpose", "who", "focus", "skip", "how", "answers", "risks",
                             "out_of_scope"}
    assert sections["focus"] == [] and notes == ""
