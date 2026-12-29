"""Tests for the judge's text tools: numbers with units, and answers split into claims."""

import pytest

from rag_titan.evaluation.judge import compare_numbers, copied, numbers_of, split_claims


def values(text):
    return [(number["value"], number["unit"]) for number in numbers_of(text)]


@pytest.mark.parametrize("text, found", [
    ("within 14 days", [(14, "day")]),
    ("within 14 working days", [(14, "day")]),
    ("a 14-day notice", [(14, "day")]),
    ("under six hours", [(6, "hour")]),
    ("twenty-five days", [(25, "day")]),
    ("less than 150 euros per night", [(150, "euro")]),
    ("150 € or $40 or £3", [(150, "euro"), (40, "dollar"), (3, "pound")]),
    ("2.5% or 10 per cent", [(2.5, "percent"), (10, "percent")]),
    ("1,000 euros", [(1000, "euro")]),
    ("the 3rd floor", [(3, "floor")]),
    ("5 to 40 words", [(5, None), (40, "word")]),
    ("in 2024", [(2024, None)]),
    ("one of the rooms, pick one.", []),
    ("To reset it, one must hold the button", []),
    ("within 1 day or twenty-one days", [(1, "day"), (21, "day")]),
    ("the Fennick M3 router and the E9 lamp", []),
    ("version 2.0, 3rd-party", [(2.0, None), (3, "party")]),
    ("", []),
])
def test_numbers_are_found_with_their_unit(text, found):
    assert values(text) == found


def test_the_number_text_is_kept_for_messages():
    assert numbers_of("within 14 working days")[0]["text"] == "14 working days"


def test_a_different_number_is_wrong_and_names_what_the_evidence_says():
    result = compare_numbers("within 25 days", "within 20 days")
    assert result["wrong"] == ["25 days (the evidence says 20 days)"]


def test_a_different_unit_is_wrong():
    assert compare_numbers("14 weeks", "within 14 days")["wrong"]


def test_digits_and_words_are_the_same_number():
    assert compare_numbers("within 6 hours", "under six hours") == {
        "wrong": [], "derived": [], "elsewhere": []}


def test_a_number_without_unit_matches_one_with_a_unit():
    assert not compare_numbers("the limit is 150", "150 euros")["wrong"]


def test_a_number_worked_out_from_two_evidence_numbers_is_left_to_the_judges():
    result = compare_numbers("110 euros more", "Hotels cost 150 euros. Meals cost 40 euros.")
    assert result == {"wrong": [], "derived": ["110 euros"], "elsewhere": []}


def test_a_number_next_to_the_quote_means_the_quote_is_too_short():
    result = compare_numbers("30 days", "Claim your expenses", "Claim your expenses within 30 days")
    assert result["elsewhere"] == ["30 days"] and not result["wrong"]


def test_an_answer_is_split_at_sentences_semicolons_and_joined_clauses():
    answer = ("Laptops are returned within 14 days, and a lost one is reported within a day. "
              "Passwords change every 90 days; badges are kept by the desk.")
    assert split_claims(answer) == ["Laptops are returned within 14 days",
                                    "a lost one is reported within a day",
                                    "Passwords change every 90 days",
                                    "badges are kept by the desk"]


def test_a_plain_and_or_an_abbreviation_does_not_split_a_claim():
    assert split_claims("Bring salt and pepper to the kitchen.") == [
        "Bring salt and pepper to the kitchen"]
    assert len(split_claims("Ask Dr. Lee about the travel portal booking.")) == 1
    assert split_claims("Book through the company portal, e.g. the travel desk website.") == [
        "Book through the company portal, e.g. the travel desk website"]


def test_list_lines_are_claims_and_short_pieces_join_a_neighbour():
    assert split_claims("- Book the hotel early\n- Keep every receipt") == [
        "Book the hotel early", "Keep every receipt"]
    assert split_claims("Yes. Staff may work from home on Fridays.") == [
        "Yes Staff may work from home on Fridays"]
    assert split_claims("40 euros.") == ["40 euros"]


def test_no_answer_has_no_claims_and_a_non_text_is_refused():
    assert split_claims(None) == [] and split_claims("  ") == []
    with pytest.raises(ValueError, match="must be a text"):
        split_claims(["a list"])


def test_the_same_answer_always_gives_the_same_claims():
    answer = "Hotels cost under 150 euros, but flights are booked in economy; meals are paid."
    assert split_claims(answer) == split_claims(answer)


def test_a_claim_is_copied_only_when_its_words_are_in_the_evidence_in_order():
    evidence = "Every laptop must be returned within 14 days after the last working day."
    assert copied("every laptop must be returned within 14 days", evidence)
    assert not copied("every laptop must be returned within 15 days", evidence)
    assert not copied("laptop every must be returned", evidence)
    assert not copied("", evidence)
