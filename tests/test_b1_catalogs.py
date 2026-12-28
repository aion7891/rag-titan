"""Tests for the B1 catalogs (copied facts) and the score of check 4 on them (tools/benchmarks)."""

import sys
from pathlib import Path

import pytest

BENCHMARKS = Path(__file__).resolve().parents[1] / "tools" / "benchmarks"
if not BENCHMARKS.is_dir():
    pytest.skip("tools/ is not in this copy", allow_module_level=True)
sys.path.insert(0, str(BENCHMARKS))

from b1_alternatives import score_alternatives  # noqa: E402
from b1_corpus import build_corpus  # noqa: E402


@pytest.fixture(scope="module")
def corpus():
    return build_corpus(count=12, seed=3, catalogs=2)


def span(fact, documents):
    return {"doc_id": fact["doc_id"], "start": fact["start"], "end": fact["end"],
            "quote": documents[fact["doc_id"]][fact["start"]:fact["end"]]}


def test_catalogs_copy_facts_half_the_same_half_changed_and_keep_the_sheets(corpus):
    documents, truth = corpus
    plain, _ = build_corpus(count=12, seed=3)
    assert {name: documents[name] for name in plain} == plain
    copies = [fact for fact in truth["facts"] if "copy_of" in fact]
    assert len(copies) == 16 and sum(fact["same"] for fact in copies) == 8
    originals = {f"{f['doc_id']}:{f['attribute']}": f for f in truth["facts"]
                 if "copy_of" not in f}
    for copy in copies:
        sentence = documents[copy["doc_id"]][copy["start"]:copy["end"]]
        assert copy["entity"] in sentence and all(v in sentence for v in copy["values"])
        assert (copy["values"] == originals[copy["copy_of"]]["values"]) == copy["same"]


def test_check_4_is_scored_against_the_copies(corpus):
    documents, truth = corpus
    copies = [fact for fact in truth["facts"] if "copy_of" in fact]
    same = next(c for c in copies if c["same"])
    differ = next(c for c in copies if not c["same"])

    def original(copy):
        return next(f for f in truth["facts"] if "copy_of" not in f
                    and f"{f['doc_id']}:{f['attribute']}" == copy["copy_of"])
    found = {"id": "a", "expected_evidence": [span(original(same), documents)],
             "alternative_evidence": [span(same, documents)]}
    missed = {"id": "b", "expected_evidence": [span(original(differ), documents)],
              "alternative_evidence": [span(differ, documents)]}       # a conflict called same
    numbers = score_alternatives([(found, "accept"), (missed, "accept")], truth)
    assert numbers["alternative_recall"] == (1, 1) and numbers["alternative_precision"] == (1, 2)
    assert numbers["conflict_recall"] == (0, 1) and numbers["conflicts_accepted"] == 1
    flagged = {**missed, "alternative_evidence": [], "conflicting_evidence": [span(differ,
                                                                                   documents)]}
    numbers = score_alternatives([(flagged, "review")], truth)
    assert numbers["conflict_recall"] == (1, 1) and numbers["conflict_precision"] == (1, 1)
    assert numbers["conflicts_accepted"] == 0 and numbers["records"] == 1
