"""Tests for `golden from-report`: a rewrite and a near miss of every failed question."""

import json

import pytest
from generate_fakes import DOCUMENTS, Models, verifier_reply, writer_reply

from rag_titan.evaluation import load_golden
from rag_titan.evaluation.generate.from_report import golden_from_report
from rag_titan.evaluation.generate.report_failures import failed_in_report, free_id
from rag_titan.evaluation.runtime import ModelUnavailable
from rag_titan.evaluation.verify.prompts import ANSWERS
from rag_titan.llm import FunctionLLM

QUOTE = "The daily meal allowance is 40 euros for every traveller."
REPORT = {"analysis": {"failures": [{"id": "g1", "code": "RETRIEVAL_MISS"},
                                    {"id": "g2", "code": "FALSE_ANSWER"},
                                    {"id": "g3", "code": "WRONG_ANSWER"},
                                    {"id": "zz", "code": "INCOMPLETE"},
                                    {"id": "g4", "code": "WRONG_ANSWER"},
                                    {"id": "g1", "code": "RETRIEVAL_MISS"}]}}


def records():
    """g1 answerable and checked by a person, g2 unanswerable, g3 quoting no document."""
    return [{"id": "g1", "question": "What should staff know about the daily meal allowance?",
             "expected_answer": "40 euros a day.", "required_facts": ["40 euros"],
             "expected_evidence": [QUOTE], "validated": True, "critical": True,
             "validation": {"method": "human", "at": "2026-12-01"}},
            {"id": "g2", "question": "What is the wifi password?", "answerable": False},
            {"id": "g3", "question": "How long is parental leave?", "expected_answer": "x",
             "expected_evidence": ["Parental leave is twenty weeks."]},
            {"id": "g4", "question": "Which hotels can staff book?", "expected_evidence": [
                "Hotels must cost less than 150 euros per night in every city."]}]


def run(tmp_path, report=REPORT, items=None, models=None, **options):
    path = tmp_path / "golden.json"
    path.write_text(json.dumps(items or records()), encoding="utf-8")
    models = models or Models()
    return golden_from_report(report, path, documents=DOCUMENTS, llm=models.writer,
                              verifier=models.verifier, workspace=tmp_path / "ws", **options)


def test_a_failed_question_gets_a_rewrite_and_a_near_miss(tmp_path):
    result = run(tmp_path)
    assert {key: result[key] for key in ("failed", "unknown", "skipped", "asked", "rewrites",
                                         "near_misses")} == {
        "failed": 5, "unknown": 1, "skipped": 3, "asked": 1, "rewrites": 1, "near_misses": 1}
    assert result["path"] == str(tmp_path / "golden.from-report.json")
    rewrite, near = load_golden(result["path"])
    assert rewrite["id"] == "g1-rewrite" and rewrite["question"] != records()[0]["question"]
    assert rewrite["expected_evidence"] == [QUOTE] and rewrite["required_facts"] == ["40 euros"]
    assert rewrite["from_failure"] == {"id": "g1", "code": "RETRIEVAL_MISS"}
    assert rewrite["validated"] is False
    assert not {"critical", "validation", "task_type"} & set(rewrite)
    assert rewrite["provenance"]["variant_of"] == "g1"
    assert near["id"] == "g1-near-miss" and near["answerable"] is False
    assert near["from_failure"] == {"id": "g1", "code": "RETRIEVAL_MISS"}
    assert near["validated"] is False and near["validation"]["method"] == "auto"
    assert json.loads((tmp_path / "golden.json").read_text()) == records()   # left alone
    assert (tmp_path / "golden.from-report.candidates.jsonl").exists()
    quality = json.loads((tmp_path / "golden.from-report.quality.json").read_text())
    assert quality["written"] == 2 and quality["stopped"] is None and quality["dropped"] == []


def test_a_near_miss_a_passage_answers_is_dropped_and_kept_in_the_trail(tmp_path):
    models = Models()

    def answers(messages):
        if messages[0]["content"] == ANSWERS["text"]:
            return json.dumps({"answers": [1]})
        return verifier_reply(messages)
    models.verifier = FunctionLLM(answers, model="checker")
    result = run(tmp_path, models=models)
    assert (result["rewrites"], result["near_misses"]) == (1, 0)
    trail = (tmp_path / "golden.from-report.candidates.jsonl").read_text().splitlines()
    dropped = [json.loads(line) for line in trail if json.loads(line)["decision"] == "drop"]
    assert dropped[0]["dropped_because"].startswith("a passage answers it")
    assert dropped[0]["from_failure"]["id"] == "g1"
    assert result["dropped"][0][0] == "g1"


def test_a_question_far_from_its_evidence_gets_the_keyword_rewrite(tmp_path):
    far = {**records()[0], "question": "How much money may a person spend on food when away?"}
    rewrite = run(tmp_path, items=[far])["drafts"][0]
    assert rewrite["style"] == "keyword" and rewrite["question"] == "money person spend food away"
    copy = {"id": "g9", "question": "Money, person: spend food away!", "answerable": False}
    duplicate = run(tmp_path, items=[far, copy])
    assert duplicate["rewrites"] == 0
    assert ("g1", "duplicate: g9 has the same wording") in duplicate["dropped"]
    keyword = {**far, "style": "keyword"}           # never a keyword copy of a keyword question
    again = run(tmp_path, items=[keyword])
    assert again["rewrites"] == 0
    assert "shares no word" in again["dropped"][0][1]


def test_two_drafts_worded_the_same_are_kept_once(tmp_path):
    twin = {**records()[0], "id": "g7", "question": "What should STAFF know about the daily "
                                                    "meal allowance ?"}
    report = {"analysis": {"failures": [{"id": "g1", "code": None}, {"id": "g7", "code": None}]}}
    result = run(tmp_path, report=report, items=[records()[0], twin])
    # the near misses are worded the same; the fake writer's rewrites are not
    assert [draft["id"] for draft in result["drafts"]] == ["g1-rewrite", "g1-near-miss",
                                                           "g7-rewrite"]
    assert result["dropped"] == [("g7", "duplicate: g1-near-miss has the same wording")]


def test_ids_and_files_are_never_taken_twice(tmp_path):
    taken = [*records(), {"id": "g1-rewrite", "question": "Old draft?", "answerable": False}]
    first = run(tmp_path, items=taken)
    assert [draft["id"] for draft in first["drafts"]] == ["g1-rewrite-2", "g1-near-miss"]
    second = run(tmp_path, items=taken)
    assert second["path"].endswith("golden.from-report-v2.json")
    assert free_id("a", {"a", "a-2"}) == "a-3" and free_id("b", {"a"}) == "b"


def test_the_failures_of_a_report_without_an_analysis(tmp_path):
    old = {"retrieval": {"per_query": [{"query_id": "g1", "hit_at_k": 0},
                                       {"query_id": "g2", "hit_at_k": 1}]}}
    assert failed_in_report(old) == [{"id": "g1", "code": None}]
    assert failed_in_report({**old, "analysis": {"summary": "no list"}}) == [
        {"id": "g1", "code": None}]
    assert failed_in_report(REPORT)[:2] == [{"id": "g1", "code": "RETRIEVAL_MISS"},
                                            {"id": "g2", "code": "FALSE_ANSWER"}]
    assert run(tmp_path, report=old)["drafts"][0]["from_failure"] == {"id": "g1", "code": None}


def test_nothing_failed_writes_nothing(tmp_path):
    result = run(tmp_path, report={"analysis": {"failures": []}})
    assert result["failed"] == 0 and result["path"] is None
    assert not (tmp_path / "golden.from-report.json").exists()


def test_a_stopped_model_still_writes_what_was_done(tmp_path):
    models = Models()

    def down(messages):
        raise ModelUnavailable("Ollama is not running")
    models.writer = FunctionLLM(down, model="writer-model")
    result = run(tmp_path, models=models)
    assert "Ollama is not running" in result["stopped"] and result["drafts"] == []
    assert result["path"] is None and not (tmp_path / "golden.from-report.json").exists()


def test_bad_inputs_are_clear_errors(tmp_path):
    with pytest.raises(FileNotFoundError, match="Report not found"):
        run(tmp_path, report=str(tmp_path / "missing.json"))
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        run(tmp_path, report=str(bad))
    with pytest.raises(ValueError, match="JSON object"):
        failed_in_report([1, 2])
    with pytest.raises(ValueError, match="needs a model"):
        golden_from_report(REPORT, tmp_path / "golden.json", documents=DOCUMENTS)
    assert writer_reply    # the shared fakes are the ones the generator tests use
