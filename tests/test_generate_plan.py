"""Tests for cutting documents into passages and planning which questions to write."""

import pytest

from rag_titan.evaluation.generate import make_plan, shares, split_passages
from rag_titan.evaluation.generate.plan import MIN_SEED_WORDS

PARAGRAPH = "Word " * 50


def document(paragraphs, words=50):
    return "\n\n".join(f"Paragraph {n}. " + "word " * (words - 2) for n in range(paragraphs))


def test_passages_are_exact_spans_of_the_document():
    text = document(9)
    passages = split_passages("a.md", text)
    assert passages and all(text[p["start"]:p["end"]] == p["text"] for p in passages)
    assert all(p["id"] == f"a.md@{p['start']}-{p['end']}" and p["doc_id"] == "a.md"
               for p in passages)


def test_passages_hold_about_the_target_number_of_words():
    sizes = [len(p["text"].split()) for p in split_passages("a.md", document(12))]
    assert all(size <= 200 for size in sizes) and len(sizes) == 3        # 4 paragraphs of 50


def test_a_long_paragraph_is_cut_at_sentence_ends():
    text = " ".join(f"Sentence number {n} has a few more words in it." for n in range(60))
    passages = split_passages("a.md", text)
    assert len(passages) > 1 and all(p["text"].endswith(".") for p in passages)


def test_a_small_last_piece_joins_the_passage_before_it():
    text = document(4) + "\n\nThe end."
    passages = split_passages("a.md", text)
    assert passages[-1]["text"].endswith("The end.") and len(passages[-1]["text"].split()) > 40


def test_a_short_document_is_one_passage_and_an_empty_one_none():
    assert len(split_passages("a.md", "Just a few words here.")) == 1
    assert split_passages("a.md", "   \n\n  ") == []


@pytest.mark.parametrize("value", [10, 2.5, True])
def test_a_bad_target_is_refused(value):
    with pytest.raises(ValueError, match="target_words"):
        split_passages("a.md", "text", target_words=value)


# ---- shares and the plan ----

def test_shares_add_up_and_follow_the_weights():
    parts = shares(50, {"fact": 0.3, "procedural": 0.15, "numeric": 0.1, "conditional": 0.05,
                        "unanswerable": 0.1})
    assert parts == {"fact": 21, "procedural": 11, "numeric": 7, "conditional": 4,
                     "unanswerable": 7}
    assert sum(shares(7, {"a": 1, "b": 1, "c": 1}).values()) == 7


def passages_of(sizes):
    """One document per size, each with `size` passages of 50 words."""
    return [p for n, size in enumerate(sizes)
            for p in split_passages(f"d{n}.md", document(size * 4))]


def test_the_plan_asks_for_the_mix_and_oversamples_answerable_seeds():
    plan = make_plan(passages_of([3, 3]), size=50)
    # these documents share no rare term: the 15 linked questions go to one-passage types
    assert plan["moved"] == {"comparison": 5, "multi_hop": 8, "summary": 2}
    assert plan["types"] == {"fact": 23, "procedural": 11, "numeric": 7, "conditional": 4,
                             "unanswerable": 5}
    assert len(plan["seeds"]) == 77                     # ceil(45 answerable x 1.7 = 76.5)
    assert {seed["task_type"] for seed in plan["seeds"]} == \
        {"fact", "procedural", "numeric", "conditional"}


def test_documents_get_seeds_by_the_square_root_of_their_size():
    plan = make_plan(passages_of([1, 4]), size=30)
    counts = {}
    for seed in plan["seeds"]:
        counts[seed["passage"]["doc_id"]] = counts.get(seed["passage"]["doc_id"], 0) + 1
    assert counts["d1.md"] == pytest.approx(2 * counts["d0.md"], abs=1)


def test_the_same_seed_gives_the_same_plan_and_another_seed_another():
    passages = passages_of([3, 2])
    first = make_plan(passages, size=20, seed=1)
    assert make_plan(passages, size=20, seed=1) == first
    assert make_plan(passages, size=20, seed=2) != first


def test_passages_too_short_to_ask_about_are_not_seeds():
    short = {"id": "s", "doc_id": "s.md", "start": 0, "end": 5, "text": "Title only."}
    plan = make_plan(passages_of([1]) + [short], size=10)
    assert all(seed["passage"]["id"] != "s" for seed in plan["seeds"])
    with pytest.raises(ValueError, match=f"{MIN_SEED_WORDS} words"):
        make_plan([short], size=10)


def test_a_custom_mix_and_bad_inputs():
    plan = make_plan(passages_of([2]), size=10, mix={"numeric": 1})
    assert plan["types"] == {"numeric": 10}
    assert {seed["task_type"] for seed in plan["seeds"]} == {"numeric"}
    linked = make_plan(passages_of([2]), size=10, mix={"multi_hop": 1})
    assert linked["types"] == {"fact": 10} and linked["moved"] == {"multi_hop": 10}
    with pytest.raises(ValueError, match="Unknown question types"):
        make_plan(passages_of([2]), size=10, mix={"riddle": 1})
    with pytest.raises(ValueError, match="size"):
        make_plan(passages_of([2]), size=0)
