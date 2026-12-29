"""The passage graph: rare terms, the edges they make and the edges that are left out."""

import pytest

from rag_titan.evaluation.generate.graph import passage_graph, rare_terms


def passage(doc_id, number, text):
    """A passage with its own filler words, so two passages are never near copies by accident."""
    filler = " ".join(f"word{number}x{k}" for k in range(12))
    return {"id": f"{doc_id}@{number}", "doc_id": doc_id, "text": f"{text} {filler}"}


def test_names_codes_and_numbers_with_units_are_terms():
    text = ("The Nimbra K4 kettle was designed by Arto Kell. Arto Kell works in Saltmere. "
            "It weighs 2.5 kg, costs 200 euros and keeps 60% of its heat for 24\nhours.")
    assert rare_terms(text) == {"nimbra k4", "arto kell", "saltmere", "2.5 kg", "200 euros",
                                "60%", "24 hours"}


def test_a_capital_that_only_starts_a_sentence_is_not_a_term():
    assert rare_terms("The lamp is red. Request leave.\n# Travel\nEvery trip is fine.") == set()
    assert rare_terms("Every Wendro E1 lamp ships. In Paris it rains.") == {"wendro e1", "paris"}
    assert rare_terms("# Travel policy\nAsk the HR team.") == {"hr"}


def test_a_name_wrapped_over_two_lines_is_one_term():
    assert rare_terms("It was made by Arto\nKell in New\nYork.") == {"arto kell", "new york"}


def test_a_number_followed_by_a_small_word_is_not_a_term():
    assert rare_terms("We bought 3 and sold 4 of them, 5 per box.") == set()
    assert rare_terms("A 16-inch screen") == {"16 inch"}


def test_a_shared_rare_term_links_two_documents():
    graph = passage_graph([passage("a.md", 0, "The kettle was designed by Arto Kell."),
                           passage("b.md", 1, "Arto Kell was born in Saltmere."),
                           passage("c.md", 2, "Nothing in common here.")])
    assert graph["edges"] == [{"pair": (0, 1), "weight": 0.916, "terms": ["arto kell"]}]
    assert graph["neighbours"] == {0: [1], 1: [0], 2: []}


def test_a_term_in_too_many_passages_links_nothing():
    passages = [passage(f"{n}.md", n, "Made in Saltmere.") for n in range(6)]
    assert passage_graph(passages)["edges"] == []
    passages = passages[:5]                       # 5 is still rare: max(5, 1% of the passages)
    assert len(passage_graph(passages)["edges"]) == 10


def test_near_copies_are_not_linked():
    text = "Arto Kell designed the Nimbra K4 kettle in a small studio near the old harbour."
    copies = [{"id": f"{doc}@0", "doc_id": doc, "text": text} for doc in ("a.md", "b.md")]
    assert passage_graph(copies)["edges"] == []


def test_documents_written_from_one_template_are_still_linked():
    sheet = ("This sheet describes the {p}, one of the products sold by the company. The {p} "
             "was designed by {d}. The {p} comes with a warranty of {w} months and weighs {g} "
             "grams without its cable.")
    texts = [sheet.format(p="Nimbra K4 kettle", d="Arto Kell", w=24, g=540),
             sheet.format(p="Wendro E1 lamp", d="Arto Kell", w=18, g=620)]
    passages = [{"id": f"{n}.md@0", "doc_id": f"{n}.md", "text": text}
                for n, text in enumerate(texts)]
    assert [edge["terms"] for edge in passage_graph(passages)["edges"]] == [["arto kell"]]


def test_close_passages_of_one_document_are_not_linked():
    near = [passage("a.md", n, "Arto Kell." if n in (0, 4) else "") for n in range(5)]
    assert passage_graph(near)["edges"] == []
    far = [passage("a.md", n, "Arto Kell." if n in (0, 5) else "") for n in range(6)]
    assert [edge["pair"] for edge in passage_graph(far)["edges"]] == [(0, 5)]


def test_an_edge_stays_when_one_of_its_passages_ranks_it_in_its_top():
    # 0-1 share two terms, 0-2 and 1-2 one each; with top=1, passage 2 picks (0, 2) on the tie
    passages = [passage("a.md", 0, "Arto Kell and Bena Tor. Cale Ubo."),
                passage("b.md", 1, "Arto Kell and Bena Tor. Dara Vim."),
                passage("c.md", 2, "Cale Ubo and Dara Vim.")]
    graph = passage_graph(passages, top=1)
    assert [edge["pair"] for edge in graph["edges"]] == [(0, 1), (0, 2)]
    assert graph["neighbours"] == {0: [1, 2], 1: [0], 2: [0]}
    assert len(passage_graph(passages)["edges"]) == 3


def test_a_passage_keeps_an_edge_that_only_the_other_side_ranks_high():
    names = ["Arto Kell", "Bena Tor", "Cale Ubo", "Dara Vim"]
    hub = passage("hub.md", 0, ". ".join(names) + ".")
    passages = [hub] + [passage(f"{n}.md", n, f"{name}.") for n, name in enumerate(names, 1)]
    graph = passage_graph(passages, top=2)        # the hub ranks 2, each spoke ranks its only one
    assert graph["neighbours"][0] == [1, 2, 3, 4]


def test_the_same_passages_give_the_same_graph():
    passages = [passage(f"{n % 3}.md", n, f"Arto Kell. Unit K{n % 2 + 2}.") for n in range(5)]
    assert passage_graph(passages) == passage_graph([dict(p) for p in passages])


def test_empty_and_single_inputs_give_an_empty_graph():
    assert passage_graph([]) == {"edges": [], "neighbours": {}}
    assert passage_graph([passage("a.md", 0, "Arto Kell.")]) == {"edges": [],
                                                                "neighbours": {0: []}}


@pytest.mark.parametrize("top", [0, -1, 1.5, True, "5"])
def test_top_must_be_a_whole_number_of_at_least_1(top):
    with pytest.raises(ValueError, match="top"):
        passage_graph([], top=top)
