"""The facts a writer of linked questions sees: bridge facts for multi-hop, alike facts first."""

import random

from linked_fakes import PASSAGES, facts_of

from rag_titan.evaluation.generate.checks import question_problems
from rag_titan.evaluation.generate.offer import offer_facts

KETTLE, LAMP, STUDIO = (facts_of(passage) for passage in PASSAGES)


def quotes(offered):
    return {label: fact["quote"] for label, fact in offered.items()}


def test_a_multi_hop_writer_sees_only_the_facts_that_name_the_bridge():
    offered = quotes(offer_facts([KETTLE, STUDIO], ["arto kell"], set(), random.Random(0),
                                 "multi_hop"))
    assert sorted(offered) == ["A1", "B1"]
    assert all("Arto Kell" in quote for quote in offered.values())
    plain = offer_facts([KETTLE, STUDIO], ["arto kell"], set(), random.Random(0))
    assert len(plain) == 6                                # other types see three of each


def test_without_a_bridge_fact_on_each_side_the_multi_hop_writer_sees_all():
    no_bridge = [fact for fact in STUDIO if "Arto Kell" not in fact["quote"]]
    offered = offer_facts([KETTLE, no_bridge], ["arto kell"], set(), random.Random(0),
                          "multi_hop")
    assert len(offered) == 5 and "Arto Kell" in offered["A1"]["quote"]


def test_a_comparison_writer_sees_the_most_alike_facts_first():
    for seed in range(5):
        offered = quotes(offer_facts([KETTLE, LAMP], ["arto kell"], set(), random.Random(seed),
                                     "comparison"))
        assert "weighs 1.2 kg" in offered["A1"] and "weighs 2.5 kg" in offered["B1"]
        assert len(offered) == 6


def test_the_labels_of_linked_facts_count_as_a_leak():
    reply = {"question": "How long does the Mordane F2 router run on one charge?",
             "expected_answer": "It runs 11 hours, as passage A2 says.",
             "required_facts": ["11 hours"]}
    problems = question_problems(reply, ["The Mordane F2 router runs 11 hours on a charge."])
    assert problems[0].startswith('it refers to its source ("passage A2")')
    for words in ("The exit in passageway B is 11 hours away.",
                  "A passage across the bay takes 11 hours."):
        assert question_problems({**reply, "expected_answer": words}, [words]) == []
