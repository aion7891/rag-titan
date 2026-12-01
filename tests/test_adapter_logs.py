"""Tests for reading logs (runs_from_jsonl) and evaluating them (evaluate_logs)."""

import json

import pytest
from test_evaluate_any import DOCUMENTS, RECORDS, outside_rag

from rag_titan.evaluation import evaluate_any
from rag_titan.evaluation.adapters import LoggedRag, evaluate_logs, runs_from_jsonl


def write_log(path, runs):
    path.write_text("\n".join(json.dumps(run) for run in runs) + "\n", encoding="utf-8")
    return path


def logged(fault, records=RECORDS):
    """Runs as a framework would log them, under its own field names."""
    rag, runs = outside_rag(fault), []
    for record in records:
        output = rag(record["question"])
        run = {"query": record["question"], "response": output["answer"],
               "docs": output["retrieved"], "reranked": output["reranked"],
               "context": output["context"], "abstained": output["abstained"]}
        runs.append(run)
    return runs


RENAME = {"query": "question", "response": "answer", "docs": "retrieved"}


@pytest.mark.parametrize("fault", ["healthy", "reverse_rerank", "single_shot"])
def test_logs_give_the_same_diagnosis_as_the_live_system(tmp_path, fault):
    runs = runs_from_jsonl(write_log(tmp_path / "log.jsonl", logged(fault)), RENAME)
    from_logs = evaluate_logs(runs, RECORDS, documents=DOCUMENTS, show=False)
    live = evaluate_any(outside_rag(fault), RECORDS, documents=DOCUMENTS, show=False)
    assert from_logs["analysis"]["codes"] == live["analysis"]["codes"]
    assert from_logs["retrieval"]["summary"]["recall_at_k"] == \
        live["retrieval"]["summary"]["recall_at_k"]


def test_logged_runs_are_matched_by_id_or_by_question_text():
    runs = [{"id": RECORDS[0]["id"], "answer": "x"},
            {"question": "  " + RECORDS[1]["question"] + " ", "answer": "y"}]
    report = evaluate_logs(runs, RECORDS[:2], show=False)
    assert report["analysis"]["questions"]["total"] == 2


def test_golden_questions_without_a_logged_run_are_left_out_and_named():
    runs = [{"id": record["id"], "answer": "x"} for record in RECORDS[:3]]
    report = evaluate_logs(runs, RECORDS[:5], show=False)
    assert report["analysis"]["questions"]["total"] == 3
    assert report["warnings"][0].startswith("2 golden questions have no logged run")
    assert RECORDS[3]["id"] in report["warnings"][0]


def test_a_log_keeps_only_the_latencies_it_recorded():
    report = evaluate_logs([{"id": RECORDS[0]["id"], "answer": "x"},
                            {"id": RECORDS[1]["id"], "answer": "y", "latency_ms": 900}],
                           RECORDS[:2], show=False)
    assert report["end_to_end"]["p50_latency_ms"] == 900
    assert LoggedRag.measures_time is False


TWICE = [{"id": RECORDS[0]["id"], "answer": "x"},
         {"question": RECORDS[0]["question"], "answer": "y"}]


@pytest.mark.parametrize("runs, words", [
    ([{"id": "nope", "answer": "x"}], "Logged run 1: no golden question"),
    (TWICE, "in the logs twice (runs 1 and 2)"),
])
def test_unknown_and_repeated_questions_are_refused(runs, words):
    with pytest.raises(ValueError, match=words.replace("(", "\\(").replace(")", "\\)")):
        evaluate_logs(runs, RECORDS, show=False)


def test_golden_questions_with_the_same_text_are_refused_for_logs():
    twins = [{"id": "a", "question": "Same?"}, {"id": "b", "question": "Same?"}]
    with pytest.raises(ValueError, match="'a' and 'b' have the same text"):
        evaluate_logs([{"id": "a", "answer": "x"}], twins, show=False)


# ---- reading the file ----

def test_blank_lines_are_skipped_and_rename_maps_the_names(tmp_path):
    path = tmp_path / "log.jsonl"
    path.write_text('{"query": "q?", "response": "a"}\n\n{"id": 7, "response": "b"}\n',
                    encoding="utf-8")
    assert runs_from_jsonl(path, {"query": "question", "response": "answer"}) == \
        [{"question": "q?", "answer": "a"}, {"id": 7, "answer": "b"}]


@pytest.mark.parametrize("text, words", [
    ('{"id": 1, "answer": "x"}\nnot json\n', "line 2: not valid JSON"),
    ('[1, 2]\n', "line 1: must be a JSON object"),
    ('{"id": 1, "response": "x"}\n', "line 1: unknown fields ['response']; map them with rename"),
    ('{"answer": "x"}\n', "line 1: needs the question's 'id' or its 'question' text"),
    ('\n\n', "has no runs"),
])
def test_a_bad_log_names_the_line_and_the_fix(tmp_path, text, words):
    path = tmp_path / "log.jsonl"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError) as error:
        runs_from_jsonl(path)
    assert words in str(error.value)


def test_a_missing_file_and_a_bad_rename_are_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match="Log file not found"):
        runs_from_jsonl(tmp_path / "nope.jsonl")
    with pytest.raises(ValueError, match="rename must be a dict"):
        runs_from_jsonl(tmp_path / "nope.jsonl", rename=[("a", "b")])
