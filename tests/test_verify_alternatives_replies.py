"""Tests for check 4's replies: words instead of JSON, quotes not found, wrong numbers."""

import json

from test_verify_alternatives import DOCUMENTS, INDEX, RECORD, checker, listed, without

from rag_titan.evaluation import check_golden
from rag_titan.evaluation.verify import verify_question
from rag_titan.evaluation.verify.alternatives import find_alternatives
from rag_titan.evaluation.verify.prompts import ALTERNATIVES_JSON


def test_a_conflict_whose_quote_is_not_found_still_waits_for_review_with_its_passage():
    def misquoting(user):
        number = listed(user)[DOCUMENTS["old.md"]]
        return {"answers": [{"passage": number, "quote": "allowance went down to 35 euros"}]}
    result = verify_question(RECORD, checker(misquoting), INDEX, False)
    [conflict] = result["record"]["conflicting_evidence"]
    assert result["decision"] == "review" and result["alternatives"]["unverified"] == 1
    assert conflict["quote"] == DOCUMENTS["old.md"] and "35 euros" in conflict["answer"]
    assert check_golden([result["record"]], DOCUMENTS)["problems"] == []


def test_a_judgement_in_words_is_turned_into_json_by_a_short_call():
    words = "Passage [1] answers it: a daily meal allowance of 40 euros."

    def convert(user):
        assert user.endswith(words) and not listed(user.split("Your judgement:")[0])
        return {"answers": [{"passage": 1, "quote": "a daily meal allowance of 40 euros"}]}
    found = find_alternatives(checker(lambda user: words, convert=convert), RECORD,
                              without("old.md"))
    assert found["checked"] is True
    assert [item["doc_id"] for item in found["alternative_evidence"]] == ["travel.md"]


def test_a_passage_number_in_words_before_the_json_is_not_taken_for_the_reply():
    def chatty(user):
        number = listed(user)[DOCUMENTS["travel.md"]]
        return (f"Passage [{number}] answers it. " + json.dumps(
            {"answers": [{"passage": number, "quote": "a daily meal allowance of 40 euros"}]}))
    calls = []
    found = find_alternatives(checker(chatty, calls), RECORD, without("old.md"))
    assert found["alternative_evidence"] and ALTERNATIVES_JSON["text"] not in calls
