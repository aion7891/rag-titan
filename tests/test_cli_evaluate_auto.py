"""Tests for `rag-titan evaluate --files docs/ --auto` (scripted models, no Ollama)."""

import json

import pytest
from generate_fakes import DOCUMENTS, Models
from judge_fakes import scripted
from test_cli_evaluate import fake_parts

import rag_titan.app as app
import rag_titan.config as config
import rag_titan.evaluation.end_to_end as end_to_end
import rag_titan.evaluation.generate as generate
import rag_titan.evaluation.judge.models as judge_models
import rag_titan.factory as factory
import rag_titan.verifier_llm as verifier_llm
from rag_titan import cli
from rag_titan.llm import FunctionLLM

HAND_WRITTEN = [
    {"id": "q1", "question": "How long is the meal allowance per day?", "answerable": True,
     "expected_answer": "40 euros", "required_facts": ["40 euros"], "validated": True,
     "expected_evidence": ["The daily meal allowance is 40 euros for every traveller."]},
    {"id": "q2", "question": "When are passwords changed?", "answerable": True,
     "expected_answer": "Every 90 days", "required_facts": ["90 days"],
     "expected_evidence": ["Passwords are changed every 90 days on every company account."]},
    {"id": "q3", "question": "How much may a hotel cost per night?", "answerable": True,
     "expected_answer": "Less than 150 euros", "required_facts": ["150 euros"],
     "validation": {"method": "auto", "confidence": 0.95},
     "expected_evidence": ["Hotels must cost less than 150 euros per night in every city."]},
    {"id": "q4", "question": "Which class is required for short flights?", "answerable": True,
     "expected_answer": "Economy class", "required_facts": ["Economy"],
     "validation": {"method": "auto", "confidence": 0.5},
     "expected_evidence": ["Economy class is required for all flights under six hours."]},
]


def failing(messages):
    raise AssertionError("no writer or checker call was expected")


@pytest.fixture
def project(tmp_path, monkeypatch):
    """docs/, scripted writer, checker and judges, a fake RAG; returns (folder, calls)."""
    monkeypatch.setattr(config, "load_dotenv", None)
    monkeypatch.setattr(end_to_end, "build_rag_parts", fake_parts)
    monkeypatch.setattr(app, "build_rag_parts", fake_parts)
    models, judged = Models(), []
    monkeypatch.setattr(factory, "build_llm", lambda settings: models.writer)
    monkeypatch.setattr(verifier_llm, "build_verifier_llm",
                        lambda settings, provider, model: models.verifier)
    monkeypatch.setattr(judge_models, "role_models", lambda settings, choices: {
        role: scripted(role, judged) for role in ("judge", "reviewer", "adjudicator")})
    (tmp_path / "docs").mkdir()
    for name, text in DOCUMENTS.items():
        (tmp_path / "docs" / name).write_text(text, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    return tmp_path, {"models": models, "judged": judged}


def evaluate(*extra):
    cli.main(["evaluate", "--files", "docs", "--auto", "--size", "4", "--output", "report.json",
              *extra])


def scored(folder):
    return json.loads((folder / "report.json").read_text())["analysis"]["questions"]["total"]


def test_no_golden_set_writes_one_judges_it_and_scores_the_judged_questions(project, capsys):
    folder, calls = project
    evaluate("--judge")
    out = capsys.readouterr().out
    records = json.loads((folder / "golden.json").read_text(encoding="utf-8"))
    passed = sum(r["validation"]["judge"]["status"] == "pass" for r in records)
    assert out.index("Golden set:") < out.index("Golden judge:") < out.index("Reports saved")
    assert f"{len(records)} questions: 0 checked by a person, {passed} passed the judge" in out
    assert f"scored on {passed} (level judged)" in out and scored(folder) == passed
    assert "The documents are the ones golden.json was written from." in out
    quality = json.loads((folder / "golden.quality.json").read_text(encoding="utf-8"))
    assert sorted(quality["documents"]) == ["it.md", "travel.md"]


def test_an_unchanged_set_is_reused_with_no_writer_checker_or_judge_call(project, capsys,
                                                                          monkeypatch):
    folder, calls = project
    evaluate("--judge")
    before, judged = (folder / "golden.json").read_text(), len(calls["judged"])
    calls["models"].writer = calls["models"].verifier = FunctionLLM(failing, model="x")
    capsys.readouterr()
    evaluate("--judge")
    out = capsys.readouterr().out
    assert "Using golden.json (to write a new set: --regenerate)." in out
    assert len(calls["judged"]) == judged                     # every verdict from the cache
    assert (folder / "golden.json").read_text() == before and "Reports saved" in out


def test_a_changed_document_is_named_and_regenerate_writes_and_uses_a_new_set(project, capsys):
    folder, _ = project
    evaluate()
    first = (folder / "golden.json").read_text()
    (folder / "docs" / "it.md").write_text(DOCUMENTS["it.md"] + " Badges are grey.")
    (folder / "docs" / "hr.md").write_text("You get 20 leave days every year.")
    capsys.readouterr()
    evaluate()
    out = capsys.readouterr().out
    assert "Warning: the documents changed since golden.json was written: changed it.md; " \
           "added hr.md." in out
    evaluate("--regenerate")
    out = capsys.readouterr().out
    assert (folder / "golden.json").read_text() == first          # never overwritten
    v2 = json.loads((folder / "golden-v2.json").read_text(encoding="utf-8"))
    assert "Written: golden-v2.json" in out and "golden-v2.json was written from" in out
    assert f"scored on {scored(folder)} (level auto)" in out and scored(folder) <= len(v2)


def test_a_hand_written_set_cannot_tell_and_auto_scores_what_was_checked(project, capsys):
    folder, _ = project
    (folder / "golden.json").write_text(json.dumps(HAND_WRITTEN), encoding="utf-8")
    evaluate()
    out = capsys.readouterr().out
    assert "Note: cannot tell if the documents changed since golden.json" in out
    assert "4 questions: 1 checked by a person, 1 accepted by the generator, 4 not judged; " \
           "scored on 2 (level auto)." in out              # q4: confidence 0.5 is too low
    assert "Review the others: rag-titan golden review golden.json" in out
    assert scored(folder) == 2


def test_require_validated_picks_the_level_and_nothing_checked_is_a_clear_stop(project, capsys):
    folder, _ = project
    evaluate()
    with pytest.raises(SystemExit) as error:
        evaluate("--require-validated", "yes")
    assert "no golden question is checked enough to score with" in str(error.value)
    assert "scored on 0 (level yes)" in capsys.readouterr().out


def test_size_and_brief_reach_the_generator(project, monkeypatch):
    seen = []

    def stop(**options):
        seen.append(options)
        raise RuntimeError("stop here")
    monkeypatch.setattr(generate, "generate_golden", stop)
    with pytest.raises(RuntimeError):
        evaluate("--size", "7", "--brief", "b.md")
    assert seen[0]["size"] == 7 and seen[0]["brief"] == "b.md" and seen[0]["files"]


@pytest.mark.parametrize("extra, words", [
    (["--auto", "--input", "data.json"], "drop --input"),
    (["--auto", "--questions", "q.json"], "drop --questions"),
    (["--auto", "--runs", "logs.jsonl"], "drop --runs"),
    (["--auto", "--retrieval-only"], "drop --retrieval-only"),
    (["--auto", "--size", "0"], "--size must be at least 1"),
    (["--judge"], "--judge go with --auto"),
    (["--regenerate", "--brief", "b.md"], "--regenerate, --brief go with --auto"),
])
def test_wrong_uses_are_clear_messages(project, extra, words):
    folder, calls = project
    with pytest.raises(SystemExit) as error:
        cli.main(["evaluate", "--files", "docs", *extra])
    assert words in str(error.value) and not (folder / "golden.json").exists()


def test_auto_needs_files(project):
    with pytest.raises(SystemExit) as error:
        cli.main(["evaluate", "--auto"])
    assert "give --files" in str(error.value)
