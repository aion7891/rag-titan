"""Tests for judge_golden(): the whole set, files written, reruns, only, stops and warnings."""

import json

import pytest
from judge_fakes import DOCS, QUOTE, good_reply, record, scripted

from rag_titan.evaluation.judge import judge_golden
from rag_titan.evaluation.trust import is_trusted


def golden_set(*records):
    """Two records by default: one that passes, one with a claim the evidence lacks."""
    return list(records) or [record(expected_answer=QUOTE),
                             record(id="g-0002", provenance={"generator": "writer"},
                                    validation={"method": "auto", "confidence": 0.93})]


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A folder with docs/ and golden.json; returns (golden path, call log)."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "docs").mkdir()
    for name, text in DOCS.items():
        (tmp_path / "docs" / name).write_text(text, encoding="utf-8")
    path = tmp_path / "golden.json"
    path.write_text(json.dumps(golden_set()), encoding="utf-8")
    return path, []


def judge(path, log, **options):
    """judge_golden with two scripted judges that give the same fitting replies."""
    return judge_golden(str(path), files=["docs"], judge=scripted("a", log),
                        reviewer=scripted("b", log), workspace="ws", show=False, **options)


def test_verdicts_go_into_the_set_and_golden_judge_json(project):
    path, log = project
    result = judge(path, log)
    saved = json.loads(path.read_text(encoding="utf-8"))
    block = saved[0]["validation"]["judge"]
    assert block["status"] == "pass" and block["models"]["reviewer"] == "b"
    assert saved[1]["validation"]["judge"]["status"] == "fix"
    assert saved[1]["validation"]["confidence"] == 0.93          # what was there stays
    assert "validated" not in saved[0]                    # a person's word only
    assert (path.parent / "golden.original.json").is_file()
    verdicts = json.loads((path.parent / "golden.judge.json").read_text(encoding="utf-8"))
    assert set(verdicts["records"]) == {"g-0001", "g-0002"}
    assert verdicts["records"]["g-0001"]["labels"]["b"]["labels"]
    assert result["summary"]["status"] == {"pass": 1, "fix": 1, "unsure": 0}
    assert is_trusted(saved[0], "judged") and not is_trusted(saved[1], "judged")


def test_one_model_at_a_time_and_a_rerun_costs_nothing(project):
    path, log = project
    judge(path, log)
    assert log == sorted(log) and set(log) == {"a", "b"}       # all of A, then all of B
    before = [path.read_bytes(), (path.parent / "golden.judge.json").read_bytes()]
    log.clear()
    result = judge(path, log)
    assert log == [] and result["summary"]["judged"] == 0
    assert [path.read_bytes(), (path.parent / "golden.judge.json").read_bytes()] == before


def test_an_edited_record_is_judged_again_and_the_others_are_kept(project):
    path, log = project
    judge(path, log)
    saved = json.loads(path.read_text(encoding="utf-8"))
    saved[1]["expected_answer"] = QUOTE
    path.write_text(json.dumps(saved), encoding="utf-8")
    result = judge(path, log)
    assert result["summary"]["judged"] == 1
    assert result["records"][1]["validation"]["judge"]["status"] == "pass"


def test_only_picks_records_by_their_last_verdict(project):
    path, log = project
    judge(path, log)                                       # g-0001 pass, g-0002 fix
    saved = json.loads(path.read_text(encoding="utf-8"))
    for item in saved:
        item["question"] += " Please."                     # both changed since judged
    saved.append(record(id="g-0003", question="When is a laptop returned?"))
    path.write_text(json.dumps(saved), encoding="utf-8")
    result = judge(path, log, only="fix")
    assert result["summary"]["judged"] == 1 and "validation" not in result["records"][2]
    assert not is_trusted(result["records"][0], "judged")     # changed, not judged again
    result = judge(path, log, only=["new"])
    assert result["summary"]["judged"] == 1
    assert result["records"][2]["validation"]["judge"]["status"] == "fix"


@pytest.mark.parametrize("only, words", [("fix,maybe", "got maybe"), ([], "got nothing")])
def test_a_wrong_only_is_refused(project, only, words):
    path, log = project
    with pytest.raises(ValueError, match=words):
        judge(path, log, only=only)


def test_a_run_out_of_calls_stops_cleanly_and_goes_on_later(project):
    path, log = project
    result = judge(path, log, max_calls=0)
    assert "limit of 0 model calls" in result["summary"]["stopped"]
    assert "validation" not in json.loads(path.read_text(encoding="utf-8"))[0]
    result = judge(path, log)
    assert result["summary"]["stopped"] is None and result["summary"]["judged"] == 2


def test_a_list_is_judged_in_memory_and_nothing_is_written(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    log = []
    result = judge_golden(golden_set(), documents=DOCS, judge=scripted("a", log),
                          reviewer=scripted("b", log), workspace=None, show=False)
    assert result["path"] is None and result["verdicts"] is None
    assert result["records"][0]["validation"]["judge"]["status"] == "pass"
    assert list(tmp_path.iterdir()) == []


def test_a_judge_that_wrote_the_records_is_named_in_a_warning(project, capsys):
    path, log = project
    result = judge_golden(str(path), files=["docs"], judge=scripted("writer", log),
                          reviewer=scripted("b", log), workspace="ws")
    assert result["summary"]["warnings"] == [
        "the judge writer also wrote 1 of these records: a model is kind to its own work; "
        "another model checks better"]
    out = capsys.readouterr().out
    assert "Golden judge: 2 records (2 judged now, 0 unchanged)" in out
    assert "Warning: the judge writer" in out and "Next: rag-titan golden review" in out


def test_judges_that_disagree_go_to_the_adjudicator(project):
    path, log = project
    referee = scripted("referee", log, reply=lambda messages: {"decisions": {}})
    result = judge_golden(str(path), files=["docs"], judge=scripted("a", log),
                          reviewer=scripted("b", log, reply=lambda messages: good_reply()),
                          adjudicator=referee,
                          workspace="ws", show=False)
    first = result["records"][0]["validation"]["judge"]
    assert log[-1] == "referee" and first["status"] == "unsure"     # asked last
    assert first["models"]["adjudicator"] == "referee"


@pytest.mark.parametrize("options, words", [
    ({"reviewer": None}, "one judge alone is not a review"),
    ({"reviewer": "same"}, "another model than the judge"),
    ({"files": None}, "reads the documents the records quote"),
    ({"documents": lambda doc_id: ""}, "reads the whole documents"),
])
def test_wrong_inputs_are_clear_errors(project, options, words):
    path, log = project
    a = scripted("a", log)
    given = {"files": ["docs"], "judge": a, "reviewer": scripted("b", log), **options}
    if options.get("reviewer") == "same":
        given["reviewer"] = scripted("a", log)
    if "documents" in options:
        given["files"] = None
    with pytest.raises(ValueError, match=words):
        judge_golden(str(path), workspace="ws", show=False, **given)
    assert log == []
