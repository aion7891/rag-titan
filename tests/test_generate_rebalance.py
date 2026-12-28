"""Rebalancing: top-up rounds for short types, hardening easy questions, the difficulty target."""

import json

from generate_fakes import DOCUMENTS, verifier_reply, writer_reply
from linked_fakes import PASSAGES as LINKED
from test_generate_styles import ASKED, PASSAGES, context, original

from rag_titan.evaluation import generate_golden
from rag_titan.evaluation.generate.outputs import summary_text
from rag_titan.evaluation.generate.rebalance import (
    TOP_UP_ROUNDS,
    difficulty_gaps,
    harden_easy,
    top_up_rounds,
    top_up_seeds,
)
from rag_titan.evaluation.verify.prompts import CANNOT
from rag_titan.llm import FunctionLLM

HARDER = "What sum do people on business trips get each day to spend on food?"


def test_top_up_seeds_are_only_for_the_short_types_and_oversampled():
    seeds = top_up_seeds(PASSAGES, {"numeric": 2, "fact": 0}, "0:top-up:1")
    assert len(seeds) == 4 and {s["task_type"] for s in seeds} == {"numeric"}   # ceil(2 x 1.7)
    assert top_up_seeds(PASSAGES, {"fact": 1}, "a") != top_up_seeds(PASSAGES, {"fact": 3}, "b")
    assert top_up_seeds(PASSAGES, {"multi_hop": 2}, "0:top-up:1") == []      # no linked passages
    assert {s["task_type"] for s in top_up_seeds(LINKED, {"multi_hop": 1}, "x")} == {"multi_hop"}
    assert top_up_seeds(PASSAGES, {}, "x") == [] and top_up_seeds(PASSAGES, {"fact": 0}, "x") == []


def test_top_up_rounds_stop_when_nothing_is_short_or_after_two_rounds():
    missing, waves = {"fact": 3}, []

    def run_wave(seeds):
        waves.append(len(seeds))
        missing["fact"] -= 2                  # each round fills 2
        return None
    assert top_up_rounds(PASSAGES, lambda: dict(missing), run_wave, 0) == (None, 2)
    assert waves == [6, 2] and TOP_UP_ROUNDS == 2      # ceil(3 x 1.7), then ceil(1 x 1.7)
    assert top_up_rounds(PASSAGES, lambda: {}, run_wave, 0) == (None, 0)
    always = top_up_rounds(PASSAGES, lambda: {"fact": 9}, lambda seeds: None, 0)
    assert always == (None, 2)                        # never more than two rounds
    assert top_up_rounds(PASSAGES, lambda: {"fact": 1}, lambda seeds: "limit", 0) == ("limit", 1)
    picked = []
    top_up_rounds(LINKED, lambda: {"fact": 3}, lambda seeds: picked.append(
        [s["passage"]["id"] for s in seeds]), 0)
    assert len(picked) == 2 and picked[0] != picked[1]      # each round its own seed


def easy(record_id, score, question=ASKED):
    record = {**original(record_id, question), "difficulty": "easy", "difficulty_score": score}
    return {"decision": "accept", "passage": "travel.md@0-248", "record": record}


def medium(record_id):
    record = {**original(record_id), "difficulty": "medium", "difficulty_score": 0.4}
    return {"decision": "accept", "record": record}


def test_easy_questions_above_the_target_are_hardened_easiest_first():
    candidates = [easy("g-0001", 0.2), easy("g-0002", 0.05), medium("g-0003")]
    assert harden_easy(candidates, context([HARDER]), 1) is None     # 2 easy of 3: target 1
    hardened = candidates[1]["record"]
    assert hardened["question"] == HARDER and hardened["difficulty"] != "easy"
    assert hardened["provenance"]["hardened_from"] == ASKED and hardened["id"] == "g-0002"
    assert hardened["expected_evidence"] == original()["expected_evidence"]
    assert candidates[0]["record"]["question"] == ASKED                # one was enough
    trail = candidates[3]
    assert trail["decision"] == "hardened" and trail["question"] == ASKED
    assert trail["requested_style"] == "harden" and trail["record"] is None


def test_a_paraphrase_that_fails_or_stays_easy_leaves_the_question_as_it_was():
    candidates = [easy("g-0001", 0.1), easy("g-0002", 0.2), medium("g-0003")]
    harden_easy(candidates, context([HARDER, HARDER], verifier_answer=CANNOT), 1)
    assert [c["record"]["question"] for c in candidates[:2]] == [ASKED, ASKED]
    assert [c["decision"] for c in candidates[3:]] == ["drop", "drop"]     # it tries the next
    assert candidates[3]["dropped_because"].startswith("round trip")
    still_easy = "How much is the meal money for travellers each day?"
    plain = [easy("g-0001", 0.1), easy("g-0002", 0.2), medium("g-0003")]
    harden_easy(plain, context([still_easy, still_easy]), 1)
    assert plain[0]["record"]["question"] == ASKED and "still easy" in plain[3]["dropped_because"]


def test_a_paraphrase_with_the_wording_of_a_kept_question_is_not_used():
    candidates = [easy("g-0001", 0.1), easy("g-0002", 0.2), medium("g-0003")]
    taken = context([HARDER, HARDER])
    taken["questions"].add(" ".join(HARDER.lower().rstrip("?").split()))
    harden_easy(candidates, taken, 1)
    assert [c["record"]["question"] for c in candidates[:2]] == [ASKED, ASKED]


def test_nothing_is_hardened_when_the_easy_share_is_on_target():
    candidates = [easy("g-0001", 0.1), medium("g-0002"), medium("g-0003")]
    harden_easy(candidates, context([]), 1)
    assert len(candidates) == 3
    assert harden_easy([], context([]), 1) is None


def test_the_difficulty_short_of_the_target_is_reported():
    records = [{"difficulty": level} for level in ["easy"] * 6 + ["medium"] * 3 + ["hard"]]
    gaps = difficulty_gaps(records)
    assert gaps == {"target": {"easy": 3, "medium": 4, "hard": 3},
                    "short": {"medium": 1, "hard": 2}}
    assert difficulty_gaps([{"answerable": False}]) == {"target": {}, "short": {}}
    quality = {"written": 10, "candidates": 10, "yield": 1.0, "accept": 10, "review": 0,
               "drop": 0, "types": {}, "difficulty": {}, "short": {}, "drop_reasons": {},
               "calls": {}, "stopped": None, "top_ups": 1, "hardened": 2,
               "short_difficulty": gaps["short"]}
    text = summary_text(quality, 2, "golden.json")
    assert "rebalanced: 1 top-up rounds for short types · 2 easy questions reworded" in text
    assert "difficulty short of the 30/40/30 target: medium 1, hard 2" in text


def test_a_run_records_its_rebalancing(tmp_path):
    result = generate_golden(documents=DOCUMENTS, size=8, llm=FunctionLLM(writer_reply),
                             verifier=FunctionLLM(verifier_reply, model="checker"),
                             output=tmp_path / "golden.json", workspace=tmp_path / "ws",
                             styles=None, show=False)
    quality = json.loads((tmp_path / "golden.quality.json").read_text(encoding="utf-8"))
    # the fake writer cannot make procedural or conditional questions: both rounds are tried
    assert quality["top_ups"] == result["quality"]["top_ups"] == TOP_UP_ROUNDS
    assert quality["hardened"] >= 1 and "rebalanced:" in result["summary"]
    assert sum(quality["difficulty_target"].values()) == sum(quality["difficulty"].values())
    hardened = [r for r in result["questions"] if "hardened_from" in r["provenance"]]
    assert len(hardened) == quality["hardened"]
