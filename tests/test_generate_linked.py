"""Questions that need several passages: seeds from linked passages, the writer, its checks."""

import json
import random

from generate_fakes import DOCUMENTS as FAKE_DOCUMENTS
from generate_fakes import verifier_reply, writer_reply
from linked_fakes import DOCUMENTS, PASSAGES, evidence_verifier, facts_of, linked_writer

from rag_titan.evaluation import check_golden, generate_golden
from rag_titan.evaluation.generate import make_plan
from rag_titan.evaluation.generate.linked import linked_problems, offer_facts, write_linked
from rag_titan.evaluation.generate.prompts import LINKED
from rag_titan.evaluation.generate.relational import relational_seeds
from rag_titan.llm import FunctionLLM


def test_linked_passages_make_pair_and_group_seeds():
    wanted = {"multi_hop": 2, "comparison": 5, "summary": 1, "fact": 9}
    seeds, moved = relational_seeds(PASSAGES, PASSAGES, wanted, 1.7, random.Random(0))
    assert moved == {"comparison": 2}                       # 3 edges for 5 comparisons
    counts = {kind: sum(s["task_type"] == kind for s in seeds) for kind in wanted}
    assert counts == {"multi_hop": 4, "comparison": 6, "summary": 2, "fact": 0}
    assert all(s["terms"] == ["arto kell"] and s["passage"] is s["passages"][0] for s in seeds)
    assert {len(s["passages"]) for s in seeds if s["task_type"] == "summary"} == {3}


def test_a_short_passage_is_never_part_of_a_seed():
    usable = PASSAGES[:2]
    seeds, moved = relational_seeds(PASSAGES, usable, {"summary": 1, "multi_hop": 1}, 1.7,
                                    random.Random(0))
    assert moved == {"summary": 1}
    assert all(p in usable for s in seeds for p in s["passages"])


def test_the_plan_mixes_linked_and_single_seeds_the_same_way_every_time():
    mix = {"fact": 1, "multi_hop": 1}
    plan = make_plan(PASSAGES, size=4, mix=mix, seed=3)
    assert plan["types"] == {"fact": 2, "multi_hop": 2} and plan["moved"] == {}
    assert {s["task_type"] for s in plan["seeds"]} == {"fact", "multi_hop"}
    assert make_plan(PASSAGES, size=4, mix=mix, seed=3) == plan


def test_the_offered_facts_name_the_shared_term_first_and_skip_used_ones():
    kettle, lamp = facts_of(PASSAGES[0]), facts_of(PASSAGES[1])
    offered = offer_facts([kettle, lamp], ["arto kell"], set(), random.Random(0))
    assert sorted(offered) == ["A1", "A2", "A3", "B1", "B2", "B3"]
    assert "Arto Kell" in offered["A1"]["quote"] and "Arto Kell" in offered["B1"]["quote"]
    used = {(f["doc_id"], f["start"], f["end"]) for f in lamp}
    assert offer_facts([kettle, lamp], ["arto kell"], used, random.Random(0)) == {}


def reply(question, labels, answer, facts):
    return {"question": question, "expected_answer": answer, "required_facts": facts,
            "facts": labels}


def test_the_code_checks_of_a_linked_question():
    kettle, studio = facts_of(PASSAGES[0]), facts_of(PASSAGES[2])
    offered = {"A1": kettle[0], "B1": studio[0]}
    seed = {"task_type": "multi_hop", "passages": PASSAGES[::2], "terms": ["arto kell"]}
    answer = f"{kettle[0]['quote']} {studio[0]['quote']}"
    good = reply("Which kettle did the man with the studio in Saltmere design?", ["b1", "A1"],
                 answer, ["Nimbra K4 kettle"])
    chosen, problems = linked_problems(good, offered, seed)
    assert problems == [] and chosen == [studio[0], kettle[0]]      # multi-hop: the writer's order
    _, problems = linked_problems({**good, "required_facts": ["harbour town", "Nimbra K4"]},
                                  offered, seed)                    # two things side by side
    assert problems == ["a multi-hop answer comes from the passage of the last hop (A) only; "
                        "['harbour town'] asks two things side by side, not one through the other"]
    given = {**good, "required_facts": ["Arto Kell runs a small design studio", "Nimbra K4 kettle"],
             "question": "Which kettle was designed by the man who runs a small design studio "
                         "in the harbour town of Saltmere?"}         # the first hop only repeated
    assert linked_problems(given, offered, seed)[1] == []
    assert given["required_facts"] == ["Nimbra K4 kettle"]
    two = {**offered, "A2": kettle[2]}                 # a last hop of two facts: one holds it
    assert linked_problems({**good, "facts": ["B1", "A1", "A2"]}, two, seed)[1] == []
    _, problems = linked_problems({**good, "facts": ["A1"]}, offered, seed)
    assert problems[0] == "use a fact of every passage: none from B"
    _, problems = linked_problems({**good, "facts": ["C9"]}, offered, seed)
    assert problems[0].startswith("facts must list the labels")
    named = {**good, "question": "In which town does Arto Kell run a design studio?"}
    assert "writes the shared words" in linked_problems(named, offered, seed)[1][0]
    as_comparison = {**seed, "task_type": "comparison"}
    assert linked_problems(named, offered, as_comparison)[1] == [
        "each passage needs a required fact copied from its own fact: none from B"]
    both = {**named, "required_facts": ["small kitchens", "Saltmere"]}
    assert linked_problems(both, offered, as_comparison)[1] == []


def test_a_summary_needs_facts_of_three_passages_of_its_group():
    facts = [facts_of(p)[0] for p in PASSAGES]
    offered = {"A1": facts[0], "B1": facts[1], "C1": facts[2]}
    seed = {"task_type": "summary", "passages": PASSAGES + PASSAGES[:1], "terms": ["arto kell"]}
    answer = " ".join(f["quote"] for f in facts)
    asked = "What is known about the designer Arto Kell and his work?"
    each = ["small kitchens", "Wendro E1", "Saltmere"]           # one per passage
    assert linked_problems(reply(asked, ["A1", "B1", "C1"], answer, each),
                           offered, seed)[1] == []            # 3 of a group of 4 is enough
    four = {**offered, "D1": facts_of(PASSAGES[0])[1]}
    every = each + ["1.2 kg"]                                    # a summary: one per passage
    whole = f"{answer} {four['D1']['quote']}"
    assert linked_problems(reply(asked, sorted(four), whole, every), four, seed)[1] == []
    pair = {"task_type": "comparison", "passages": PASSAGES[:2], "terms": ["arto kell"]}
    assert "1 to 3" in linked_problems(reply(asked, ["A1", "B1"], whole, every), four, pair)[1][-1]
    _, problems = linked_problems(reply(asked, ["A1", "B1"], answer, each), offered, seed)
    assert problems[0] == "use facts of 3 passages at least: none from C, D"


def test_a_writer_that_finds_nothing_to_ask_skips_the_seed_without_a_retry(tmp_path):
    calls = []

    def skipping(messages):
        if messages[0]["content"] == LINKED["text"]:
            calls.append(messages[-1]["content"])
            return json.dumps({"skip": True})
        return linked_writer(messages)
    result = generate_golden(documents=DOCUMENTS, size=1, mix={"comparison": 1}, styles=None,
                             llm=FunctionLLM(skipping, model="writer"),
                             verifier=FunctionLLM(evidence_verifier, model="checker"),
                             output=tmp_path / "g.json", workspace=tmp_path / "ws", show=False)
    assert result["questions"] == [] and set(result["quality"]["drop_reasons"]) == {"skipped"}
    assert calls and not any("Your last" in call for call in calls)      # never asked again


def test_a_failed_linked_question_is_written_again_once():
    replies = iter([{"question": "Why?", "expected_answer": "x", "required_facts": ["x"],
                     "facts": ["A1"]}])
    offered = offer_facts([facts_of(PASSAGES[0]), facts_of(PASSAGES[2])], ["arto kell"],
                          set(), random.Random(0))
    seed = {"task_type": "multi_hop", "passages": PASSAGES[::2], "terms": ["arto kell"]}
    calls = []

    def answer(messages):
        calls.append(messages[-1]["content"])
        return json.dumps(next(replies, None)) if len(calls) == 1 else linked_writer(messages)
    _, chosen, problems = write_linked(FunctionLLM(answer), offered, seed)
    assert problems == [] and len(chosen) == 2 and len(calls) == 2
    assert "Your last question failed these checks" in calls[1]


def test_a_run_writes_checked_multi_hop_questions(tmp_path):
    result = generate_golden(documents=DOCUMENTS, size=2, mix={"multi_hop": 1},
                             llm=FunctionLLM(linked_writer, model="writer"),
                             verifier=FunctionLLM(evidence_verifier, model="checker"),
                             output=tmp_path / "golden.json", workspace=tmp_path / "ws",
                             show=False)
    records = result["questions"]
    assert len(records) == 2 and {r["task_type"] for r in records} == {"multi_hop"}
    for record in records:
        assert len({item["doc_id"] for item in record["expected_evidence"]}) == 2
        assert record["provenance"]["shared_terms"] == ["arto kell"]
        assert "arto kell" not in record["question"].lower()
    assert check_golden(records, DOCUMENTS)["problems"] == []


def test_the_summary_says_when_linked_questions_had_to_be_moved(tmp_path):
    result = generate_golden(documents=FAKE_DOCUMENTS, size=6, llm=FunctionLLM(writer_reply),
                             verifier=FunctionLLM(verifier_reply, model="checker"),
                             output=tmp_path / "golden.json", workspace=tmp_path / "ws",
                             show=False)
    assert result["quality"]["moved"] == {"comparison": 1, "multi_hop": 1}
    assert ("too few linked passages, written as one-passage questions: comparison 1, "
            "multi_hop 1") in result["summary"]
