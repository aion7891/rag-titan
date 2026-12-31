"""Tests for golden_split: shares per type, groups that stay together, critical in both."""

import pytest

from rag_titan.evaluation.golden_split import evidence_groups, split_golden


def record(number, task_type="fact", doc="a.md", start=None, **extra):
    """A golden record with a span of its own (start), or one that starts where it is told."""
    begin = number * 100 if start is None else start
    base = {"id": f"q{number:02d}", "question": f"Question {number}?", "task_type": task_type,
            "expected_evidence": [{"doc_id": doc, "start": begin, "end": begin + 50}]}
    base.update(extra)
    return base


def ids(records):
    return [record["id"] for record in records]


def test_every_type_is_split_in_the_same_share_and_nothing_is_lost():
    records = [record(n) for n in range(10)] + [record(n, "numeric") for n in range(10, 20)]
    split = split_golden(records, test=0.3, seed=0)
    assert split["by_type"] == {"fact": {"tune": 7, "test": 3}, "numeric": {"tune": 7, "test": 3}}
    assert sorted(ids(split["tune"]) + ids(split["test"])) == ids(records)
    assert not set(ids(split["tune"])) & set(ids(split["test"]))
    assert ids(split["test"]) == sorted(ids(split["test"]))             # file order kept


def test_the_same_seed_gives_the_same_split_and_another_seed_another():
    records = [record(n) for n in range(30)]
    first = ids(split_golden(records, seed=0)["test"])
    assert first == ids(split_golden(list(records), seed=0)["test"])
    assert first != ids(split_golden(records, seed=1)["test"])


def test_shared_evidence_quotes_and_rewrites_stay_together():
    records = [record(1), record(2, start=120),                         # overlaps q01's span
               record(3, doc="b.md", start=120),                        # same place, other doc
               record(4, expected_evidence=["Refunds take 14 days."]),
               record(5, expected_evidence=["refunds  take 14 DAYS."]),   # the same quote
               record(6, provenance={"variant_of": "q03"}, expected_evidence=[]),
               record(7, alternative_evidence=[{"doc_id": "a.md", "start": 700, "end": 720}],
                      start=900),
               record(8, start=710)]                                     # q07's alternative
    groups = [ids(group) for group in evidence_groups(records)]
    assert groups == [["q01", "q02"], ["q03", "q06"], ["q04", "q05"], ["q07", "q08"]]
    split = split_golden(records, test=0.5, seed=3)
    for group in groups:
        sides = {"test" if member in ids(split["test"]) else "tune" for member in group}
        assert len(sides) == 1


def test_mixed_groups_count_each_question_by_its_own_type():
    records = []
    for n in range(10):       # an answerable question and the near miss written from it
        records.append(record(n))
        records.append(record(n + 50, "unanswerable", answerable=False, expected_evidence=[],
                              provenance={"variant_of": f"q{n:02d}"}))
    split = split_golden(records, test=0.3, seed=0)
    assert split["by_type"]["unanswerable"] == {"tune": 7, "test": 3}
    assert split["groups"] == 10


def test_critical_questions_are_in_both_parts():
    records = [record(n) for n in range(6)] + [record(9, critical=True)]
    split = split_golden(records, test=0.5, seed=0)
    assert "q09" in ids(split["tune"]) and "q09" in ids(split["test"])
    assert split["critical"] == 1 and sum(split["by_type"]["fact"].values()) == 6


@pytest.mark.parametrize("options, words", [
    ({"test": 0}, "between 0 and 1"), ({"test": 1}, "between 0 and 1"),
    ({"test": True}, "between 0 and 1"), ({"seed": 1.5}, "whole number"),
])
def test_wrong_options_are_refused(options, words):
    with pytest.raises(ValueError, match=words):
        split_golden([record(1), record(2)], **options)
    with pytest.raises(ValueError, match="at least 2 questions that are not critical"):
        split_golden([record(1), record(2, critical=True)])


def test_a_group_that_would_not_bring_the_share_closer_stays_in_tune():
    pair = [record(1), record(2, start=120)]                            # one group of 2
    records = pair + [record(5)]
    for seed in range(10):                  # 30% of 3 is 1: never the pair, whatever the draw
        assert len(split_golden(records, test=0.3, seed=seed)["test"]) == 1


def test_a_small_set_whose_groups_mix_types_still_gets_a_test_part():
    pair = [record(1), record(2, start=120)]                            # fact + fact
    mixed = [record(3, "numeric"), record(4, "numeric", start=320),     # numeric + numeric
             record(5, "unanswerable", answerable=False, expected_evidence=[],
                    provenance={"variant_of": "q03"})]                  # + its near miss
    for seed in range(6):     # each type alone would stay as close: the total decides
        assert ids(split_golden(pair + mixed, test=0.3, seed=seed)["test"]) == ["q01", "q02"]
