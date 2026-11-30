"""Tests for the weakness map: which kind of question fails in which way."""

import pytest

from rag_titan.evaluation.analysis.advice import RULES, advice
from rag_titan.evaluation.analysis.weakness import FLAG_Z, weakness_map, z_score


def make(task_type, passed, **codes):
    """records and metadata for a slice with `passed` right and failures by code."""
    records = [{"id": f"{task_type}-ok{n}", "answerable": True, "outcome": True, "code": None}
               for n in range(passed)]
    for code, count in codes.items():
        records += [{"id": f"{task_type}-{code}{n}", "answerable": True, "outcome": False,
                     "code": code} for n in range(count)]
    return records, {r["id"]: {"task_type": task_type} for r in records}


def build(*parts):
    """Join several make() results."""
    records, metadata = [], {}
    for part_records, part_metadata in parts:
        records += part_records
        metadata.update(part_metadata)
    return records, metadata


def design_example():
    """
    The worked example of the design: multi_hop fails at retrieval, 38 of 60, the others 15
    of 180. Cells are per code, so the numbers hold when all of them are the same code.
    """
    return build(make("fact", 111, RETRIEVAL_PARTIAL=9), make("numeric", 36, RETRIEVAL_PARTIAL=4),
                 make("multi_hop", 22, RETRIEVAL_PARTIAL=38),
                 make("conditional", 18, RETRIEVAL_PARTIAL=2))


def test_z_score_matches_a_hand_calculation():
    # slice 38 of 60, the rest 15 of 180: pooled 53/240
    assert z_score(38, 60, 15, 180) == pytest.approx(8.895, abs=0.001)
    assert z_score(10, 100, 10, 100) == 0
    assert z_score(5, 100, 20, 100) < 0


def test_z_score_is_none_when_nobody_or_everybody_failed():
    assert z_score(0, 50, 0, 50) is None
    assert z_score(50, 50, 50, 50) is None


def test_the_design_example_flags_multi_hop_with_its_numbers():
    records, metadata = design_example()
    cells = weakness_map(records, metadata, ["task_type"])

    assert [(c["slice"], c["code"]) for c in cells] == [("task_type=multi_hop",
                                                         "RETRIEVAL_PARTIAL")]
    assert cells[0]["count"] == 38 and cells[0]["n"] == 60
    assert cells[0]["z"] == pytest.approx(8.9, abs=0.05)
    assert cells[0]["excess"] == pytest.approx(33.0, abs=0.05)       # 60 x (0.633 - 0.083)
    assert "iterative" in cells[0]["try"]["rag_titan"]


def test_a_cell_is_flagged_only_above_the_line():
    records, metadata = build(make("a", 40, X=10), make("b", 40, X=4))
    assert z_score(10, 50, 4, 44) < FLAG_Z                      # 20% against 9%: too weak
    assert weakness_map(records, metadata, ["task_type"]) == []

    records, metadata = build(make("a", 40, X=30), make("b", 40, X=4))
    assert [c["slice"] for c in weakness_map(records, metadata, ["task_type"])] == \
        ["task_type=a"]


def test_a_slice_below_30_questions_is_never_flagged():
    records, metadata = build(make("small", 0, X=20), make("big", 200))
    assert weakness_map(records, metadata, ["task_type"]) == []


def test_a_rest_below_30_questions_is_never_flagged():
    records, metadata = build(make("a", 5, X=35), make("b", 20))
    assert weakness_map(records, metadata, ["task_type"]) == []


def test_fewer_than_5_failures_is_never_flagged_however_clean_the_rest():
    records, metadata = build(make("a", 26, X=4), make("b", 200))
    assert z_score(4, 30, 0, 200) > FLAG_Z                      # the z score alone would flag it
    assert weakness_map(records, metadata, ["task_type"]) == []


def test_only_slices_that_fail_more_are_flagged_not_slices_that_fail_less():
    records, metadata = build(make("good", 60), make("bad", 30, X=30))
    assert [c["slice"] for c in weakness_map(records, metadata, ["task_type"])] == \
        ["task_type=bad"]


def test_cells_are_listed_by_excess_failures_largest_first():
    records, metadata = build(make("small", 30, X=30), make("large", 10, X=60),
                              make("fine", 200))
    cells = weakness_map(records, metadata, ["task_type"])
    assert [c["slice"] for c in cells] == ["task_type=large", "task_type=small"]
    assert cells[0]["excess"] > cells[1]["excess"]


def test_each_failure_code_is_its_own_cell():
    records, metadata = build(make("a", 20, X=20, Y=20), make("b", 200))
    cells = weakness_map(records, metadata, ["task_type"])
    assert {c["code"] for c in cells} == {"X", "Y"}


def test_a_key_with_one_value_has_no_cells():
    records, metadata = build(make("only", 10, X=50))
    assert weakness_map(records, metadata, ["task_type"]) == []


# ---- advice ----

def test_advice_prefers_the_rule_that_names_the_slice():
    assert "iterative" in advice("RETRIEVAL_PARTIAL", "task_type", "multi_hop")["rag_titan"]
    assert "hybrid" in advice("RETRIEVAL_MISS", "style", "paraphrase")["rag_titan"]
    assert "markdown" in advice("CHUNKING_SPLIT", "task_type", "numeric")["rag_titan"]


def test_a_topic_that_search_cannot_find_is_first_a_question_of_indexing():
    tip = advice("RETRIEVAL_MISS", "topic", "Paris office")
    assert "indexed" in tip["general"] and "rag-titan index" in tip["rag_titan"]
    assert "indexed" not in advice("RETRIEVAL_MISS", "task_type", "fact")["general"]


def test_advice_falls_back_to_the_rule_of_the_code():
    plain = advice("CHUNKING_SPLIT", "topic", "travel")
    assert "chunk_size" in plain["rag_titan"] and plain["general"]
    assert "corrective" in advice("FALSE_ANSWER", "task_type", "unanswerable")["rag_titan"]


def test_every_failure_code_has_advice_and_unknown_codes_have_none():
    from rag_titan.evaluation.analysis.attribution import CODE_STAGES
    for code in CODE_STAGES:
        assert advice(code, "topic", "x") is not None, code
    assert advice("NO_SUCH_CODE", "topic", "x") is None


def test_advice_names_only_things_that_exist():
    import re

    from rag_titan.config import get_settings
    from rag_titan.factory import CHUNKERS, RERANKERS, RETRIEVERS
    from rag_titan.rag_types.rag_registry import RAG_TYPES
    settings = set(get_settings({}))
    for *_, text in RULES:
        assert all(n in RAG_TYPES for n in re.findall(r'rag_type="(\w+)"', text))
        assert all(n in CHUNKERS for n in re.findall(r'chunker="(\w+)"', text))
        assert all(n in RETRIEVERS for n in re.findall(r'retriever="(\w+)"', text))
        assert all(n in RERANKERS for n in re.findall(r'reranker="(\w+)"', text))
        assert all(n in settings for n in re.findall(
            r"\b(top_k|top_n|chunk_size|chunk_overlap|embed_model|llm_model)\b", text))


def test_codes_are_counted_separately_so_a_mix_of_codes_in_the_rest_does_not_hide_a_cell():
    records, metadata = build(make("a", 22, RETRIEVAL_PARTIAL=38),
                              make("b", 200, RETRIEVAL_MISS=40))
    cells = weakness_map(records, metadata, ["task_type"])
    assert ("task_type=a", "RETRIEVAL_PARTIAL") in [(c["slice"], c["code"]) for c in cells]


# ---- overlapping slices ----

def two_keys(groups):
    """groups: [(task_type, topic, passed, failed code count)] -> records and metadata."""
    records, metadata = [], {}
    for number, (task, topic, passed, failures) in enumerate(groups):
        part = [{"id": f"{number}-ok{n}", "answerable": True, "outcome": True, "code": None}
                for n in range(passed)]
        part += [{"id": f"{number}-bad{n}", "answerable": True, "outcome": False, "code": "X"}
                 for n in range(failures)]
        records += part
        metadata.update({r["id"]: {"task_type": task, "topic": topic} for r in part})
    return records, metadata


def test_a_broad_cell_that_only_repeats_a_specific_one_is_folded_into_it():
    # every Paris question is a fact question: 30 of the 35 failing facts are Paris
    records, metadata = two_keys([("fact", "Paris", 10, 30), ("fact", "Other", 135, 5),
                                  ("multi", "Other", 60, 0)])
    cells = weakness_map(records, metadata)

    assert [c["slice"] for c in cells] == ["topic=Paris"]
    assert cells[0]["also_explains"] == ["task_type=fact"]


def test_a_broad_cell_with_its_own_failures_is_kept_next_to_the_specific_one():
    # only 15 of the 35 failing facts are Paris: the rest of the failures are elsewhere
    records, metadata = two_keys([("fact", "Paris", 25, 15), ("fact", "Other", 120, 20),
                                  ("multi", "Other", 60, 0)])
    cells = weakness_map(records, metadata)
    assert {c["slice"] for c in cells} >= {"task_type=fact"}
    assert all(not c["also_explains"] for c in cells)


def test_different_codes_never_explain_each_other():
    records, metadata = two_keys([("fact", "Paris", 10, 30), ("fact", "Other", 135, 0),
                                  ("multi", "Other", 60, 0)])
    for record in records:
        if record["id"].startswith("0-bad"):
            record["code"] = "Y"
    other = [r for r in records if r["id"].startswith("1-")]
    for record in other[:5]:
        record.update(code="Z", outcome=False)
    cells = weakness_map(records, metadata)
    assert {(c["slice"], c["code"]) for c in cells} >= {("topic=Paris", "Y")}
