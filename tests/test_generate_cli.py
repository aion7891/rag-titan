"""Tests for golden_from_questions() and `rag-titan golden --size / --verify`."""

import json

import pytest
from generate_fakes import DOCUMENTS, Models

import rag_titan.cli_golden_generate as cli_generate
from rag_titan import cli
from rag_titan.evaluation import check_golden, golden_from_questions
from rag_titan.evaluation.generate.prompts import EVIDENCE
from rag_titan.llm import FunctionLLM


def test_your_questions_get_checked_evidence_and_stay_word_for_word(tmp_path):
    models = Models()
    asked = ["How long do I have to return my laptop after leaving?"]
    result = golden_from_questions(asked, documents=DOCUMENTS, llm=models.writer,
                                   verifier=models.verifier, output=tmp_path / "g.json",
                                   workspace=tmp_path / "ws", show=False)
    record = result["questions"][0]
    assert record["question"] == asked[0]
    assert check_golden([record], DOCUMENTS)["problems"] == []
    assert record["expected_evidence"][0]["doc_id"] == "it.md"


def finder(passage, quote="", answer="", facts=()):
    def reply(messages):
        if messages[0]["content"] == EVIDENCE["text"]:
            return json.dumps({"passage": passage, "quote": quote, "answer": answer,
                               "required_facts": list(facts)})
        return Models().verifier.chat(messages)["content"]
    return FunctionLLM(reply, model="finder")


def test_a_question_no_passage_answers_waits_for_review_as_unanswerable(tmp_path):
    result = golden_from_questions(["What is the pet insurance allowance for staff?"],
                                   documents=DOCUMENTS, llm=finder(0), output=tmp_path / "g.json",
                                   workspace=tmp_path / "ws", show=False)
    assert result["questions"] == [] and result["review"][0]["answerable"] is False


@pytest.mark.parametrize("quote, answer, facts, note", [
    ("Laptops are never returned.", "Never.", ["Never"], "the quote is not in passage 1"),
    ("Every laptop must be returned within 14 days after the last working day.",
     "Every laptop must be returned within 14 days after the last working day, according to "
     "the document.", ["14 days"], "the answer refers to its source"),
    ("Every laptop must be returned within 14 days after the last working day.",
     "Within 14 days after the last working day.", ["14 days", "the IT help desk"],
     "required facts not copied"),
])
def test_your_question_that_fails_a_check_is_kept_for_review_with_a_note(tmp_path, quote,
                                                                          answer, facts, note):
    llm = finder(1, quote=quote, answer=answer, facts=facts)
    result = golden_from_questions(["How long do I have to return my laptop?"],
                                   documents=DOCUMENTS, llm=llm, output=tmp_path / "g.json",
                                   workspace=tmp_path / "ws", show=False)
    written = json.loads((tmp_path / "g.json").read_text(encoding="utf-8"))
    assert result["questions"] == [] and [r["decision"] for r in written] == ["review"]
    assert written[0]["question"] == "How long do I have to return my laptop?"
    assert note in written[0]["note"] and note in result["summary"]


def test_a_disagreeing_round_trip_keeps_your_question_for_review(tmp_path):
    llm = finder(1, quote="Every laptop must be returned within 14 days after the last working "
                          "day.", answer="Within 14 days after the last working day.",
                 facts=["14 days"])
    disagreeing = FunctionLLM(lambda messages: "I think it is 30 days.", model="checker")
    result = golden_from_questions(["How long do I have to return my laptop?"],
                                   documents=DOCUMENTS, llm=llm, verifier=disagreeing,
                                   output=tmp_path / "g.json", workspace=tmp_path / "ws",
                                   show=False)
    assert result["review"][0]["expected_evidence"][0]["doc_id"] == "it.md"
    assert "round trip" in result["summary"]


def test_bad_inputs_are_refused():
    with pytest.raises(ValueError, match="needs a model"):
        golden_from_questions(["q?"], documents=DOCUMENTS)
    with pytest.raises(ValueError, match="non-empty list of texts"):
        golden_from_questions([], documents=DOCUMENTS, llm=Models().writer)


# ---- the command line ----

@pytest.fixture
def project(tmp_path, monkeypatch):
    models = Models()
    monkeypatch.setattr(cli_generate, "build_llm", lambda settings: models.writer)
    monkeypatch.setattr(cli_generate, "build_verifier_llm",
                        lambda settings, provider, model: models.verifier if model else None)
    (tmp_path / "docs").mkdir()
    for name, text in DOCUMENTS.items():
        (tmp_path / "docs" / name).write_text(text, encoding="utf-8")
    return tmp_path


def test_size_generates_a_golden_set_from_the_files(project, capsys):
    cli.main(["golden", "--files", str(project / "docs"), "--size", "4", "--output",
              str(project / "golden.json"), "--workspace", str(project / "ws"),
              "--verifier-model", "checker"])
    out = capsys.readouterr().out
    records = json.loads((project / "golden.json").read_text(encoding="utf-8"))
    assert records and "Golden set:" in out
    assert {r["provenance"]["verifier"] for r in records if r["answerable"]} == {"checker"}


def test_verify_checks_your_questions_from_a_file(project, capsys):
    (project / "q.txt").write_text("How long do I have to return my laptop?\n", encoding="utf-8")
    cli.main(["golden", "--files", str(project / "docs"), "--questions", str(project / "q.txt"),
              "--verify", "--output", str(project / "g.json"), "--workspace", str(project / "ws")])
    assert "1 questions: accepted" in capsys.readouterr().out


@pytest.mark.parametrize("extra, words", [
    (["--size", "4"], "--size and --verify need --files"),
    (["--files", "x", "--size", "4", "--questions", "q.txt"], "not both"),
    (["--files", "x", "--verify"], "--verify needs --questions"),
    (["--files", "x", "--size", "0"], "--size must be at least 1"),
    ([], "give --questions"),
])
def test_options_that_do_not_go_together_are_refused(project, extra, words):
    with pytest.raises(SystemExit) as error:
        cli.main(["golden", *extra])
    assert words in str(error.value)


def test_the_old_template_mode_is_unchanged(project, capsys):
    (project / "q.txt").write_text("How many leave days?\n", encoding="utf-8")
    cli.main(["golden", "--questions", str(project / "q.txt"), "--output",
              str(project / "t.json")])
    assert "Wrote" in capsys.readouterr().out
    assert json.loads((project / "t.json").read_text())[0]["validated"] is False
