"""Style rewrites: keyword and noisy by code, paraphrase by the model, all inside the set size."""

import json
import random

import pytest
from generate_fakes import DOCUMENTS, verifier_reply, writer_reply

from rag_titan.evaluation import check_golden, generate_golden
from rag_titan.evaluation.generate import split_passages
from rag_titan.evaluation.generate.outputs import quality_of, summary_text
from rag_titan.evaluation.generate.rewrites import paraphrase_candidate, rewrite_stage
from rag_titan.evaluation.generate.styles import (
    keyword_style,
    noisy_style,
    paraphrase_problems,
    style_counts,
)
from rag_titan.evaluation.verify import PassageIndex
from rag_titan.evaluation.verify.prompts import CANNOT
from rag_titan.llm import FunctionLLM

PASSAGES = [p for name, text in sorted(DOCUMENTS.items()) for p in split_passages(name, text)]
QUOTE = "The daily meal allowance is 40 euros for every traveller."
ASKED = "How much is the daily meal allowance for travellers?"


def original(record_id="g-0001", question=ASKED):
    start = DOCUMENTS["travel.md"].index(QUOTE)
    return {"id": record_id, "question": question, "expected_answer": QUOTE,
            "required_facts": ["40 euros"], "answerable": True, "task_type": "numeric",
            "expected_evidence": [{"doc_id": "travel.md", "start": start,
                                   "end": start + len(QUOTE), "quote": QUOTE}],
            "provenance": {"generator": "w"}, "validation": {"confidence": 0.95}}


def context(writer_replies, verifier_answer="It is 40 euros a day."):
    replies = iter(writer_replies)
    return {"generator": FunctionLLM(lambda m: json.dumps({"question": next(replies)})),
            "verifier": FunctionLLM(lambda m: verifier_answer), "index": PassageIndex(PASSAGES),
            "questions": set()}


def test_a_keyword_rewrite_keeps_2_to_5_content_words_and_negations():
    assert keyword_style(ASKED) == "daily meal allowance travellers"
    assert keyword_style("Which laptops are not returned to the IT help desk?") == \
        "laptops not returned help desk"
    assert keyword_style("What should staff know about the meal allowance?") == \
        "staff meal allowance"
    assert keyword_style("How long do I have to return my laptop after leaving the company?") \
        == "long return laptop after leaving"                     # 5 words at most
    assert keyword_style("What is it?") is None and keyword_style("Where is Saltmere?") is None
    assert keyword_style("What steps must be taken before booking a business trip?") == \
        "steps taken before booking business"                    # modal verbs are filler


def test_a_keyword_rewrite_keeps_the_names_and_codes_of_a_long_question():
    asked = ("What color light blinks after resetting the Mordane R7 kettle and what color "
             "light blinks after resetting the Parsec H3 speaker?")
    assert keyword_style(asked) == "color mordane r7 parsec h3"      # not "color light blinks"
    assert keyword_style("How long does the Fennick M3 router run on 2 batteries?") == \
        "long fennick m3 2 batteries"                              # numbers first too
    assert keyword_style("Do the Mordane R7, Parsec H3 and Zandor B5 ship with a cable?") is None


def test_a_noisy_rewrite_swaps_two_letters_and_keeps_numbers_and_codes():
    noisy = noisy_style("How long does the Nimbra K4 kettle need for 2 litres?", random.Random(3))
    assert noisy == noisy_style("How long does the Nimbra K4 kettle need for 2 litres?",
                                random.Random(3))
    assert noisy.islower() and not noisy.endswith("?") and "k4" in noisy and " 2 " in noisy
    plain = "how long does the nimbra k4 kettle need for 2 litres"
    changed = [n for n, (a, b) in enumerate(zip(noisy, plain)) if a != b]
    assert len(noisy) == len(plain) and len(changed) == 2 and changed[1] == changed[0] + 1
    assert noisy_style("Is it ok?", random.Random(0)) is None
    assert all(noisy_style("Is it all booked?", random.Random(n)) != "is it all booked"
               for n in range(30))                         # swapping "oo" would show nothing


def test_the_styles_split_the_size_and_natural_must_stay():
    assert style_counts(50, {"natural": 0.7, "paraphrase": 0.15, "keyword": 0.1, "noisy": 0.05}) \
        == {"natural": 35, "paraphrase": 7, "keyword": 5, "noisy": 3}
    assert style_counts(10, None) == {"natural": 10} and style_counts(3, {}) == {"natural": 3}
    with pytest.raises(ValueError, match="Unknown question styles"):
        style_counts(10, {"natural": 1, "shouty": 1})
    with pytest.raises(ValueError, match="natural must be above 0"):
        style_counts(10, {"keyword": 1})


@pytest.mark.parametrize("reworded, problem", [
    (ASKED, "is the original question"),
    ("How much is the daily meal allowance for each traveller?", "still uses the evidence"),
    ("According to the text, what sum do people get each day for food?", "refers to its source"),
    ("Why?", "words"),
])
def test_a_paraphrase_must_reword_the_evidence_words(reworded, problem):
    assert problem in " ".join(paraphrase_problems(ASKED, reworded, [QUOTE]))


def test_a_paraphrase_of_a_long_question_must_also_raise_the_gap_by_a_tenth():
    quote = ("Staff who travel abroad for work must book economy flights and hotels, and must "
             "claim expenses within 30 days.")
    asked = "When must staff who travel abroad for work and book economy flights and hotels " \
            "claim expenses?"
    one_word = asked.replace("abroad", "overseas")            # 1 of 11 words: a gap of 0.09
    assert "still uses the evidence" in paraphrase_problems(asked, one_word, [quote])[0]


def test_a_paraphrase_keeps_names_codes_numbers_and_hides_shared_terms():
    good = "What sum do people on business trips get each day to spend on food?"
    assert paraphrase_problems(ASKED, good, [QUOTE]) == []
    kettle = "How much does the Nimbra K4 kettle weigh after 2 years?"
    lost = paraphrase_problems(kettle, "What is the mass of that boiler later on?",
                               ["The Nimbra K4 kettle weighs 1.2 kg."])
    assert "nimbra k4" in lost[0] and "'2'" in lost[0]
    assert "shared words" in paraphrase_problems(ASKED, f"{good[:-1]} for Arto Kell?",
                                                 [QUOTE], ["arto kell"])[-1]


def test_a_paraphrase_is_retried_once_then_round_tripped():
    good = "What sum do people on business trips get each day to spend on food?"
    made = paraphrase_candidate(original(), context([ASKED, good]))
    assert made["decision"] == "accept" and made["record"]["question"] == good
    record = made["record"]
    assert record["style"] == "paraphrase" and record["provenance"]["variant_of"] == "g-0001"
    assert record["expected_evidence"] == original()["expected_evidence"] and record["id"] is None
    assert made["confidence"] == 0.95 and record["difficulty"] in ("easy", "medium", "hard")
    refused = paraphrase_candidate(original(), context([good], verifier_answer=CANNOT))
    assert refused["decision"] == "drop" and refused["dropped_because"].startswith("round trip")
    twice = paraphrase_candidate(original(), context([ASKED, ASKED]))
    assert twice["dropped_because"] == "code checks: the paraphrase is the original question"


def test_each_original_gets_one_rewrite_of_a_style_and_a_shortfall_is_reported():
    candidates = [{"decision": "accept", "record": original()}]
    assert rewrite_stage(candidates, {"keyword": 2}, context([]), 1, 0) is None
    made = [c for c in candidates if c.get("requested_style") == "keyword"]
    assert len(made) == 1 and made[0]["record"]["question"] == "daily meal allowance travellers"
    records = [c["record"] for c in candidates]
    plan = {"size": 3, "types": {}, "styles": {"natural": 1, "keyword": 2}}
    quality = quality_of(candidates, records, plan, {}, None)
    assert quality["styles"] == {"natural": 1, "keyword": 1}
    assert quality["short_styles"] == {"keyword": 1} and quality["candidates"] == 1
    assert "rewrites short of the plan: keyword 1" in summary_text(quality, 1, "golden.json")


def test_only_accepted_questions_are_rewritten():
    candidates = [{"decision": "review", "record": original()}]
    rewrite_stage(candidates, {"keyword": 1}, context([]), 1, 0)
    assert len(candidates) == 1


def test_a_rewrite_with_the_wording_of_a_kept_question_is_a_duplicate():
    twin = original("g-0002", "Daily meal allowance for travellers: how much is it?")
    candidates = [{"decision": "accept", "record": original()}, {"decision": "accept",
                                                                  "record": twin}]
    rewrite_stage(candidates, {"keyword": 2}, context([]), 1, 0)
    decisions = sorted(c["decision"] for c in candidates if c.get("requested_style"))
    assert decisions == ["accept", "drop"]


def test_a_run_mixes_rewrites_into_the_set(tmp_path):
    result = generate_golden(documents=DOCUMENTS, size=10, llm=FunctionLLM(writer_reply),
                             verifier=FunctionLLM(verifier_reply, model="checker"),
                             output=tmp_path / "golden.json", workspace=tmp_path / "ws",
                             show=False)
    records = json.loads((tmp_path / "golden.json").read_text(encoding="utf-8"))
    by_id = {record["id"]: record for record in records}
    rewrites = [record for record in records if record["style"] != "natural"]
    assert rewrites and {r["style"] for r in rewrites} <= {"paraphrase", "keyword", "noisy"}
    for record in rewrites:
        source = by_id[record["provenance"]["variant_of"]]
        assert source["style"] == "natural" and source["answerable"]
        assert record["expected_evidence"] == source["expected_evidence"]
    assert check_golden(records, DOCUMENTS)["problems"] == []
    assert "styles: natural" in result["summary"] and len(records) <= 10
    planned = result["quality"]["planned"]
    assert planned["styles"] == {"natural": 7, "paraphrase": 1, "keyword": 1, "noisy": 1}
    assert sum(planned["types"].values()) == 7                    # questions written: 70% of 10
    plain = generate_golden(documents=DOCUMENTS, size=10, llm=FunctionLLM(writer_reply),
                            verifier=FunctionLLM(verifier_reply, model="checker"),
                            output=tmp_path / "plain.json", workspace=tmp_path / "ws",
                            styles=None, show=False)
    assert {r["style"] for r in plain["questions"]} == {"natural"}
