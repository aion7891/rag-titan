"""Tests for a generation run that stops: a model that goes down, and the call limit."""

import json

from generate_fakes import DOCUMENTS, verifier_reply, writer_reply

from rag_titan.evaluation import check_golden, generate_golden, golden_from_questions
from rag_titan.llm import FunctionLLM


def dying(reply, after, model):
    """A model that answers `after` times, then fails like an unreachable server."""
    calls = []

    def answer(messages):
        calls.append(1)
        if len(calls) > after:
            raise RuntimeError("Could not reach Ollama at http://127.0.0.1:11434")
        return reply(messages)
    return FunctionLLM(answer, model=model), calls


def generate(tmp_path, writer, verifier, output="golden.json"):
    return generate_golden(documents=DOCUMENTS, size=6, llm=writer, verifier=verifier,
                           output=tmp_path / output, workspace=tmp_path / "ws", show=False)


def test_a_model_that_goes_down_stops_the_run_and_keeps_a_valid_set(tmp_path):
    writer, _ = dying(writer_reply, 4, "writer-model")
    result = generate(tmp_path, writer, FunctionLLM(verifier_reply, model="checker"))
    stopped = result["quality"]["stopped"]
    assert "writer-model could not answer: Could not reach Ollama" in stopped
    assert "Rerun the same command to resume" in stopped and "stopped early" in result["summary"]
    records = json.loads((tmp_path / "golden.json").read_text(encoding="utf-8"))
    assert check_golden(records, DOCUMENTS)["problems"] == []
    assert (tmp_path / "golden.candidates.jsonl").exists()


def test_a_rerun_after_the_model_is_back_resumes_from_the_cache(tmp_path):
    down, _ = dying(writer_reply, 4, "writer-model")
    checker = FunctionLLM(verifier_reply, model="checker")
    generate(tmp_path, down, checker)
    back, calls = dying(writer_reply, 10**6, "writer-model")
    again = generate(tmp_path, back, checker)
    full, full_calls = dying(writer_reply, 10**6, "writer-model")
    generate_golden(documents=DOCUMENTS, size=6, llm=full, verifier=checker,
                    output=tmp_path / "fresh.json", workspace=tmp_path / "fresh", show=False)
    assert again["quality"]["stopped"] is None
    assert len(calls) == len(full_calls) - 4          # the 4 replies before the stop were kept


def test_your_questions_stop_cleanly_when_the_model_goes_down(tmp_path):
    writer, _ = dying(writer_reply, 1, "writer-model")
    asked = ["How long do I have to return my laptop after leaving?",
             "How much is the daily meal allowance for travellers?"]
    result = golden_from_questions(asked, documents=DOCUMENTS, llm=writer,
                                   verifier=FunctionLLM(verifier_reply, model="checker"),
                                   output=tmp_path / "mine.json", workspace=tmp_path / "ws",
                                   show=False)
    written = json.loads((tmp_path / "mine.json").read_text(encoding="utf-8"))
    assert [r["question"] for r in written] == asked[:1]
    assert "stopped early after 1 of 2" in result["summary"]


def test_your_questions_stop_cleanly_at_the_call_limit(tmp_path):
    asked = ["How long do I have to return my laptop after leaving?",
             "How much is the daily meal allowance for travellers?"]
    writer = FunctionLLM(writer_reply, model="writer-model")
    result = golden_from_questions(asked, documents=DOCUMENTS, llm=writer,
                                   verifier=FunctionLLM(verifier_reply, model="checker"),
                                   output=tmp_path / "mine.json", workspace=tmp_path / "ws",
                                   max_calls=1, show=False)
    assert "The limit of 1 model calls" in result["summary"]
    quality = json.loads((tmp_path / "mine.quality.json").read_text())
    assert quality["done"] < 2 and "The limit of 1 model calls" in quality["stopped"]
