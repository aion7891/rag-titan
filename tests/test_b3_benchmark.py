"""Tests for B3 (tools/benchmarks): the planted errors, the scores and a run with fake judges."""

import json
import random
import re
import sys
from pathlib import Path

import pytest

BENCHMARKS = Path(__file__).resolve().parents[1] / "tools" / "benchmarks"
# the source package on PyPI has the tests but not tools/: skip before importing from it
if not BENCHMARKS.is_dir():
    pytest.skip("tools/ is not in this copy", allow_module_level=True)
sys.path.insert(0, str(BENCHMARKS))

from b1_corpus import build_corpus  # noqa: E402
from b3_ambiguous import QUESTIONS, fact_words  # noqa: E402
from b3_mutate import INVENTED, KINDS, SKIP, b3_records, usable  # noqa: E402
from b3_mutate import _plant as plant  # noqa: E402
from b3_run import options, run_b3  # noqa: E402
from b3_score import report_lines, score_b3, share, wilson  # noqa: E402
from judge_fakes import scripted  # noqa: E402

QUESTIONS_TOO = {**QUESTIONS, "reset": "How do I reset the {e}?"}


@pytest.fixture(scope="module")
def corpus():
    return build_corpus(40, 7, 8, 0)


def b1_like(corpus):
    """A right B1-style golden set made from the fact table, plus unanswerable questions."""
    documents, facts = corpus
    records = []
    for fact in facts["facts"]:
        if fact.get("copy_of") or fact["attribute"] not in QUESTIONS_TOO:
            continue
        sentence = documents[fact["doc_id"]][fact["start"]:fact["end"]]
        records.append({"id": f"g-{len(records) + 1:04d}", "task_type": fact["kind"],
                        "question": QUESTIONS_TOO[fact["attribute"]].format(e=fact["entity"]),
                        "expected_answer": sentence, "required_facts": fact_words(sentence, fact),
                        "expected_evidence": [{"doc_id": fact["doc_id"], "start": fact["start"],
                                               "end": fact["end"], "quote": sentence}],
                        "answerable": True, "provenance": {"generator": "writer"}})
    for doc_id, absent in facts["absent"].items():
        if "warranty" in absent:
            records.append({"id": f"g-{len(records) + 1:04d}", "task_type": "unanswerable",
                            "question": QUESTIONS["warranty"].format(e=facts["entities"][doc_id]),
                            "answerable": False})
    return records


def test_every_planted_record_has_its_one_error(corpus):
    documents, facts = corpus
    golden = b1_like(corpus)
    records, truth = b3_records(golden, documents, facts, clean=20, per_kind=3)
    assert b3_records(golden, documents, facts, clean=20, per_kind=3) == (records, truth)
    kinds = [truth[record["id"]]["kind"] for record in records]
    assert kinds.count("clean") == 20 and all(kinds.count(kind) == 3 for kind in KINDS)
    base = {record["id"]: record for record in golden}
    changed = {fact["copy_of"] for fact in facts["facts"] if fact.get("same") is False}
    for record in records:
        kind, original = truth[record["id"]]["kind"], base.get(record["id"].rsplit("-", 1)[0])
        doc = (record.get("expected_evidence") or [{"doc_id": ""}])[0]["doc_id"]
        assert (Path(doc).match(SKIP) if doc else False) == (kind == "off_brief")
        if kind == "clean" and record.get("answerable") is not False:
            assert facts_at(facts, record["expected_evidence"][0]) not in changed
        if kind == "wrong_number":
            assert record["expected_answer"] != original["expected_answer"]
            assert all(fact in record["expected_answer"] for fact in record["required_facts"])
        if kind == "invented_claim":
            assert record["expected_answer"].endswith(tuple(INVENTED))
        if kind == "wrong_evidence":
            assert record["expected_evidence"][0]["start"] != \
                original["expected_evidence"][0]["start"]
        if kind == "dropped_fact":
            assert len(record["expected_answer"]) < len(original["expected_answer"])
            assert all(fact in record["expected_answer"] for fact in record["required_facts"])
        if kind == "flipped_answerable":
            assert record["answerable"] is False and "expected_answer" not in record
        if kind == "unclear_question":
            assert re.search(r"\bit\b", record["question"])
            assert original["question"] != record["question"]
        if kind == "ambiguous":
            assert facts_at(facts, record["expected_evidence"][0]) in changed


def facts_at(facts, span):
    """The "doc:attribute" key of the fact whose sentence starts the span."""
    return next(f"{fact['doc_id']}:{fact['attribute']}" for fact in facts["facts"]
                if fact["doc_id"] == span["doc_id"] and fact["start"] == span["start"])


def test_wrong_evidence_is_never_the_record_s_own_sentence(corpus):
    documents, facts = corpus
    rng = random.Random(0)
    for record, fact in usable(b1_like(corpus), documents, facts)[0]:
        moved = plant("wrong_evidence", (record, fact), documents, facts, rng)
        assert moved["expected_evidence"][0]["start"] != fact["start"]


def test_too_few_right_records_is_a_clear_error(corpus):
    documents, facts = corpus
    with pytest.raises(ValueError, match=r"B3 needs \d+ right answerable records outside "
                                         r"sheet-00\*.md; the B1 set has \d+"):
        b3_records(b1_like(corpus), documents, facts, clean=500)


def test_the_scores_count_catches_right_checks_and_false_alarms():
    def judged(record_id, status, check=None, by="judges"):
        reasons = [{"check": check, "reason": "x"}] if check else []
        return {"id": record_id, "validation": {"judge": {
            "status": status, "reasons": reasons, "decided_by": {check or "x": by}}}}
    records = [judged("c1", "pass"), judged("c2", "fix", "clear_question"),
               judged("p1", "fix", "correctness", "code"), judged("p2", "unsure", "answerable"),
               judged("p3", "pass")]
    truth = {"c1": {"kind": "clean", "check": None}, "c2": {"kind": "clean", "check": None},
             "p1": {"kind": "wrong_number", "check": "correctness"},
             "p2": {"kind": "invented_claim", "check": "faithfulness"},
             "p3": {"kind": "invented_claim", "check": "faithfulness"}}
    numbers = score_b3(records, truth)
    assert numbers["clean"] == {"total": 2, "pass": 1, "fix": 1, "unsure": 0}
    assert numbers["kinds"]["wrong_number"] == {"total": 1, "pass": 0, "fix": 1, "unsure": 0,
                                                "right_check": 1, "by_code": 1}
    assert numbers["kinds"]["invented_claim"]["right_check"] == 0
    assert [round(x, 3) for x in wilson(9, 10)] == [0.596, 0.982]
    lines = report_lines(numbers)
    assert lines[4].startswith("Planted errors caught:     2/3 = 66.7%")
    assert "Missed: p3" in lines and lines[-1].startswith("Flagged clean (fix): c2")
    assert share(0, 0) == "0/0" and share(1, 2).startswith("1/2 = 50.0% (95%: 9.5%-90.5%)")


def test_a_run_with_fake_judges_writes_the_report(corpus, tmp_path, capsys):
    golden = tmp_path / "golden.json"
    golden.write_text(json.dumps(b1_like(corpus)), encoding="utf-8")
    (tmp_path / "golden.b1.json").write_text(json.dumps({"options": {"sheets": 40,
                                                                     "catalogs": 8}}))
    args = options(["--golden", str(golden), "--clean", "20", "--per-kind", "2",
                    "--out", str(tmp_path / "b3")])
    log = []
    report = run_b3(args, {"judge": scripted("a", log), "reviewer": scripted("b", log)})
    out = capsys.readouterr().out
    assert report["options"]["sheets"] == 40 and report["options"]["seed"] == 7
    assert "B3: is the golden judge right?" in out and "Planted errors caught:" in out
    saved = json.loads((tmp_path / "b3" / "golden.b3.json").read_text(encoding="utf-8"))
    assert len(saved["rows"]) == 36
    assert saved["numbers"]["kinds"]["off_brief"]["right_check"] == 2       # the brief skips them
