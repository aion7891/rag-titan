"""`--mix` and `--styles` of `rag-titan golden --size`: parsed, checked, passed on."""

import json

import pytest
from test_generate_cli import project  # noqa: F401  (the fixture of the CLI tests)

import rag_titan.cli_golden_generate as cli_generate
from rag_titan import cli
from rag_titan.cli_shares import parse_shares
from rag_titan.evaluation.generate import STYLE_MIX, TYPE_MIX


def test_shares_are_read_from_name_number_pairs():
    assert parse_shares("fact=3, multi_hop=2", TYPE_MIX, "--mix") == {"fact": 3.0,
                                                                        "multi_hop": 2.0}
    assert parse_shares(" natural=0.7,keyword=0.3,noisy=0 ", STYLE_MIX, "--styles") == \
        {"natural": 0.7, "keyword": 0.3, "noisy": 0.0}
    assert parse_shares("NONE", STYLE_MIX, "--styles", allow_none=True) is None


@pytest.mark.parametrize("text, words", [
    ("fact=3,riddle=1", "unknown name 'riddle'; use comparison, conditional"),
    ("fact", "write name=number pairs, e.g. fact=3,procedural=1; got 'fact'"),
    ("=3", "write name=number pairs"),
    ("fact=many", "the share of 'fact' must be a number, got 'many'"),
    ("fact=-1", "must be 0 or more"),
    ("fact=nan", "must be 0 or more"),
    ("fact=inf", "must be 0 or more"),
    ("fact=1,fact=2", "'fact' is given twice"),
    ("fact=0", "give at least one share above 0"),
    ("", "give at least one share above 0"),
    ("none", "write name=number pairs"),                 # --mix cannot be turned off
])
def test_bad_shares_are_refused_with_the_option_name(text, words):
    with pytest.raises(ValueError, match="--mix") as error:
        parse_shares(text, TYPE_MIX, "--mix")
    assert words in str(error.value)


def run(project, *options):  # noqa: F811
    cli.main(["golden", "--files", str(project / "docs"), "--size", "6", "--output",
              str(project / "golden.json"), "--workspace", str(project / "ws"), *options])


def test_mix_and_styles_reach_generate_golden(project, monkeypatch):  # noqa: F811
    seen = []
    monkeypatch.setattr(cli_generate, "generate_golden", lambda **options: seen.append(options))
    run(project, "--mix", "fact=3,multi_hop=1", "--styles", "natural=8,keyword=2")
    run(project)
    run(project, "--styles", "none")
    assert seen[0]["mix"] == {"fact": 3.0, "multi_hop": 1.0}
    assert seen[0]["styles"] == {"natural": 8.0, "keyword": 2.0}
    assert seen[1]["mix"] is None and seen[1]["styles"] == STYLE_MIX
    assert seen[2]["styles"] is None


def test_the_printed_summary_and_the_quality_file_agree(project, capsys):  # noqa: F811
    run(project, "--styles", "natural=1,keyword=1", "--mix", "fact=1,numeric=1")
    out = capsys.readouterr().out
    quality = json.loads((project / "golden.quality.json").read_text(encoding="utf-8"))
    records = json.loads((project / "golden.json").read_text(encoding="utf-8"))
    assert f"Golden set: {quality['written']} questions" in out and len(records) == \
        quality["written"]
    assert quality["planned"]["styles"] == {"natural": 3, "keyword": 3}
    assert "styles: " + ", ".join(f"{k} {v}" for k, v in quality["styles"].items()) in out
    assert set(quality["planned"]["types"]) <= {"fact", "numeric"}


@pytest.mark.parametrize("options, words", [
    (["--mix", "fact=1"], "--mix, --styles and --brief go with --size"),
    (["--styles", "none"], "--mix, --styles and --brief go with --size"),
    (["--brief", "golden-brief.md"], "--mix, --styles and --brief go with --size"),
    (["--files", "docs", "--size", "4", "--mix", "riddle=1"], "--mix: unknown name 'riddle'"),
    (["--files", "docs", "--size", "4", "--styles", "keyword=1"], "natural must be above 0"),
    (["--files", "docs", "--size", "4", "--styles", "natural=x"], "--styles: the share of"),
])
def test_bad_mix_or_styles_options_stop_with_a_message(project, monkeypatch, options,  # noqa: F811
                                                       words):
    monkeypatch.chdir(project)                        # "docs" is the test's own folder
    monkeypatch.setattr(cli_generate, "generate_golden", lambda **options: pytest.fail("ran"))
    with pytest.raises(SystemExit) as error:
        cli.main(["golden", *options, "--workspace", str(project / "ws")])
    assert words in str(error.value)
