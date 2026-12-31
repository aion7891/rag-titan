"""Tests for `rag-titan golden split FILE` (no model)."""

import json

import pytest

import rag_titan.config as config
from rag_titan import cli
from rag_titan.evaluation.golden_split import split_golden


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """golden.json with 10 questions, one of them critical, in the working folder."""
    monkeypatch.setattr(config, "load_dotenv", None)
    monkeypatch.chdir(tmp_path)
    records = [{"id": f"q{n}", "question": f"Question {n}?", "task_type": "fact",
                "expected_evidence": [f"Quote number {n}."]} for n in range(10)]
    records[0]["critical"] = True
    (tmp_path / "golden.json").write_text(json.dumps(records), encoding="utf-8")
    return tmp_path


def read(folder, name):
    return [r["id"] for r in json.loads((folder / name).read_text(encoding="utf-8"))]


def test_both_parts_are_written_and_described(folder, capsys):
    cli.main(["golden", "split", "golden.json", "--test", "0.4", "--seed", "2"])
    out = capsys.readouterr().out
    tune, test = read(folder, "golden.tune.json"), read(folder, "golden.test.json")
    assert len(test) == 1 + round(0.4 * 9) and len(tune) == 10 - len(test) + 1
    assert "q0" in tune and "q0" in test
    records = json.loads((folder / "golden.json").read_text(encoding="utf-8"))
    assert test == [r["id"] for r in split_golden(records, test=0.4, seed=2)["test"]]
    assert "Split golden.json (10 questions), with the 1 critical ones in both:" in out
    assert "by type (tune/test): fact 5/4" in out                  # 9 not critical, 40%: 4
    assert "Then: rag-titan evaluate --files docs/ --golden golden.test.json" in out


def test_an_earlier_split_is_kept_unless_force(folder):
    cli.main(["golden", "split", "golden.json"])
    before = (folder / "golden.test.json").read_text(encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        cli.main(["golden", "split", "golden.json", "--seed", "5"])
    assert "golden.tune.json and golden.test.json already exist; add --force" \
        in str(error.value)
    assert (folder / "golden.test.json").read_text(encoding="utf-8") == before
    cli.main(["golden", "split", "golden.json", "--seed", "5", "--force"])


@pytest.mark.parametrize("extra, words", [
    ([], "give the golden file"),
    (["golden.json", "--test", "1.5"], "between 0 and 1"),
    (["golden.json", "--files", "docs"], "drop --files"),
    (["missing.json"], "not found"),
])
def test_wrong_uses_are_clear_messages(folder, extra, words):
    with pytest.raises(SystemExit) as error:
        cli.main(["golden", "split", *extra])
    assert words in str(error.value)
    assert not (folder / "golden.test.json").exists()


def test_test_needs_golden_split(folder):
    with pytest.raises(SystemExit) as error:
        cli.main(["golden", "score", "golden.json", "--test", "0.3"])
    assert "--test goes with rag-titan golden split FILE" in str(error.value)
