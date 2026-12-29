"""Tests for generate_golden(): the whole pipeline with a scripted writer and verifier."""

import json

import pytest
from generate_fakes import DOCUMENTS, Models

from rag_titan.evaluation import check_golden, evaluate_any, generate_golden


def run(tmp_path, size=6, models=None, **options):
    models = models or Models()
    result = generate_golden(documents=DOCUMENTS, size=size, llm=models.writer,
                             verifier=models.verifier, output=tmp_path / "golden.json",
                             workspace=tmp_path / "ws", show=False, **options)
    return result, models


def test_a_golden_set_is_written_and_every_record_passes_check_golden(tmp_path):
    result, _ = run(tmp_path)
    records = json.loads((tmp_path / "golden.json").read_text(encoding="utf-8"))
    assert records and len(records) <= 6
    assert check_golden(records, DOCUMENTS)["problems"] == []
    assert [r["id"] for r in records] == [f"g-{n:04d}" for n in range(1, len(records) + 1)]
    answerable = [r for r in records if r["answerable"]]
    assert all(r["validation"]["method"] == "auto" and r["validated"] is False for r in records)
    assert all(r["provenance"]["generator"] == "writer-model" and
               r["provenance"]["verifier"] == "checker" and "difficulty" in r for r in answerable)
    assert result["quality"]["written"] == len(records)


def test_the_candidates_and_the_quality_numbers_are_written_beside_it(tmp_path):
    result, _ = run(tmp_path)
    trail = (tmp_path / "golden.candidates.jsonl").read_text(encoding="utf-8").splitlines()
    quality = json.loads((tmp_path / "golden.quality.json").read_text(encoding="utf-8"))
    written = [line for line in trail if "requested_style" not in json.loads(line)]
    assert len(written) == quality["candidates"] and len(trail) > len(written)   # + rewrites
    assert {json.loads(line)["decision"] for line in trail} <= {"accept", "review", "drop",
                                                                "surplus", "hardened"}
    assert "Golden set:" in result["summary"] and "Not checked by a person yet" in result["summary"]


def test_an_unanswerable_question_is_made_from_an_accepted_one(tmp_path):
    result, _ = run(tmp_path, size=10)
    made = [r for r in result["questions"] if not r["answerable"]]
    assert made and made[0]["provenance"]["variant_of"].startswith("g-")
    assert "weekly" in made[0]["question"]


def test_a_rerun_makes_no_model_calls_and_never_overwrites(tmp_path):
    first, models = run(tmp_path)
    second, again = run(tmp_path)
    assert sum(again.calls.values()) == 0                      # every reply came from the cache
    assert second["path"].endswith("golden-v2.json")
    assert json.loads((tmp_path / "golden-v2.json").read_text()) == \
        json.loads((tmp_path / "golden.json").read_text())


def test_the_same_workers_and_cache_give_the_same_set_and_threads_stay_valid(tmp_path):
    threaded, _ = run(tmp_path / "a", workers=3)
    again, _ = run(tmp_path / "b", workers=3)
    assert again["questions"] == threaded["questions"]
    questions = [r["question"] for r in threaded["questions"]]
    assert len(questions) == len(set(questions))
    assert check_golden(threaded["questions"], DOCUMENTS)["problems"] == []


def test_the_call_limit_stops_the_run_and_keeps_a_valid_set(tmp_path):
    result, _ = run(tmp_path, size=10, max_calls=4)
    assert result["quality"]["stopped"].startswith("The limit of 4 model calls")
    records = json.loads((tmp_path / "golden.json").read_text(encoding="utf-8"))
    assert check_golden(records, DOCUMENTS)["problems"] == [] if records else True
    assert "stopped early" in result["summary"]


def test_no_fact_is_asked_twice_and_duplicates_are_dropped(tmp_path):
    twice = {**DOCUMENTS, "travel-copy.md": DOCUMENTS["travel.md"]}
    models = Models()
    generate_golden(documents=twice, size=12, llm=models.writer, verifier=models.verifier,
                    output=tmp_path / "g.json", workspace=tmp_path / "ws", show=False)
    records = json.loads((tmp_path / "g.json").read_text(encoding="utf-8"))
    questions = [r["question"] for r in records]
    assert len(questions) == len(set(questions))


def test_the_set_can_be_used_by_evaluate_any_right_away(tmp_path):
    result, _ = run(tmp_path)
    report = evaluate_any(lambda q: "I could not find that.", result["path"],
                          documents=DOCUMENTS, show=False)
    assert report["analysis"]["questions"]["total"] == len(json.loads(open(result["path"]).read()))


def test_review_questions_are_written_only_on_request(tmp_path):
    result, _ = run(tmp_path, include_review=True)
    records = json.loads((tmp_path / "golden.json").read_text(encoding="utf-8"))
    assert all(r["decision"] in ("accept", "review") for r in records)


@pytest.mark.parametrize("options, words", [
    ({"llm": None}, "needs a model"),
    ({"documents": lambda doc_id: "x"}, "reads the whole documents"),
])
def test_a_missing_model_or_lazy_documents_are_refused(tmp_path, options, words):
    models = Models()
    arguments = {"documents": DOCUMENTS, "size": 4, "llm": models.writer,
                 "output": tmp_path / "g.json", "workspace": tmp_path, "show": False}
    with pytest.raises(ValueError, match=words):
        generate_golden(**{**arguments, **options})


def test_the_same_model_for_both_roles_is_recorded_and_costs_its_factor(tmp_path):
    models = Models()
    result = generate_golden(documents=DOCUMENTS, size=4, llm=models.writer,
                             output=tmp_path / "g.json", workspace=tmp_path / "ws",
                             show=False)
    assert all(r["provenance"]["verifier"] == "writer-model" for r in result["questions"])
