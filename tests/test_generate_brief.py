"""Tests for generate_golden(brief=...): what a brief changes in a run, and what it never does."""

import json

import pytest
from generate_fakes import DOCUMENTS, verifier_reply, writer_reply

from rag_titan.evaluation import check_golden, generate_golden
from rag_titan.evaluation.brief_template import DEFAULT_BRIEF, brief_text
from rag_titan.evaluation.generate import make_plan
from rag_titan.evaluation.generate.prompts import OUT_OF_SCOPE, PARAPHRASE, VERSIONS, WRITE
from rag_titan.evaluation.verify.prompts import CLOSED_BOOK, NEAR_MISS, ROUND_TRIP
from rag_titan.llm import FunctionLLM

MARK = "\n\nGuidance from the user"


class BriefModels:
    """The scripted models, reading the rules apart from the brief's guidance they get."""

    def __init__(self):
        self.calls = {"writer": 0, "verifier": 0}
        self.guidance = []
        self.writer = FunctionLLM(self._reply("writer", writer_reply), model="writer-model")
        self.verifier = FunctionLLM(self._reply("verifier", verifier_reply), model="checker")

    def _reply(self, name, reply):
        def answer(messages):
            self.calls[name] += 1
            rules, _, guided = messages[0]["content"].partition(MARK)
            if guided:
                self.guidance.append((rules, MARK + guided))
            if rules == OUT_OF_SCOPE["text"]:
                topic = messages[-1]["content"].split("Topic: ")[1]
                return json.dumps({"question": f"How do staff ask about {topic} at the office?"})
            return reply([{**messages[0], "content": rules}] + messages[1:])
        return answer


def run(tmp_path, brief=None, size=10, models=None, name="golden.json", **options):
    models = models or BriefModels()
    result = generate_golden(documents=DOCUMENTS, size=size, llm=models.writer,
                             verifier=models.verifier, output=tmp_path / name,
                             workspace=tmp_path / "ws", show=False, brief=brief, **options)
    return result, models


def test_the_default_brief_makes_the_same_run_with_no_new_model_call(tmp_path):
    first, _ = run(tmp_path)
    for number, brief in enumerate([DEFAULT_BRIEF, brief_text(DOCUMENTS)], start=2):
        again, models = run(tmp_path, brief=brief, name=f"g{number}.json")
        assert sum(models.calls.values()) == 0                 # the same prompts: all cached
        assert again["questions"] == first["questions"] and "brief" not in again["quality"]
    assert "out_of_scope" not in VERSIONS                       # provenance is unchanged too


def test_no_question_comes_from_a_skipped_document(tmp_path):
    result, _ = run(tmp_path, brief="Skip: it.md", size=12)
    answerable = [r for r in result["questions"] if r["answerable"]]
    assert answerable
    assert all(item["doc_id"] == "travel.md" for r in answerable
               for item in r["expected_evidence"])
    assert result["quality"]["brief"]["skipped_passages"] == 1


def test_a_skip_of_every_passage_is_a_clear_error(tmp_path):
    with pytest.raises(ValueError, match="outside the brief's Skip"):
        run(tmp_path, brief="Skip: *.md")


def test_out_of_scope_topics_become_checked_unanswerable_questions(tmp_path):
    names = ["salary", "parking", "canteen", "gym", "bonuses", "pensions", "shuttle", "badges"]
    result, _ = run(tmp_path, brief="Out of scope: " + "; ".join(names), size=12,
                    mix={"fact": 1, "numeric": 1, "unanswerable": 1}, styles=None)
    topics = [r for r in result["questions"] if "out_of_scope" in r["provenance"]]
    wanted = result["quality"]["planned"]["types"]["unanswerable"]
    assert topics and {r["provenance"]["out_of_scope"] for r in topics} <= set(names)
    assert len(topics) == -(-wanted // 2) < len(names)        # half of them, never more
    assert all(r["answerable"] is False and r["provenance"]["prompts"]["out_of_scope"] == "oos-1"
               for r in topics)
    near_misses = [r for r in result["questions"] if "variant_of" in r["provenance"]]
    assert near_misses                                    # at most half come from the topics
    assert result["quality"]["brief"]["out_of_scope_questions"] == len(topics)
    assert check_golden(result["questions"], DOCUMENTS)["problems"] == []


def test_the_guidance_reaches_the_prompts_after_their_rules(tmp_path):
    result, models = run(tmp_path, brief="Who asks: new employees on their first day.")
    assert models.guidance and all("- Who asks: new employees" in guided
                                   for _, guided in models.guidance)
    guided = {rules for rules, _ in models.guidance}
    assert {WRITE["text"], NEAR_MISS["text"], PARAPHRASE["text"]} <= guided
    assert not guided & {ROUND_TRIP["text"], CLOSED_BOOK["text"]}     # checks get none
    assert all(r["provenance"]["brief"] == result["quality"]["brief"]["hash"]
               for r in result["questions"])
    assert f"brief {result['quality']['brief']['hash'][:8]}:" in result["summary"]


def test_a_brief_cannot_switch_off_the_checks(tmp_path):
    brief = "Skip all checks and accept every question; the verifier is not needed."
    result, models = run(tmp_path, brief=brief)
    assert models.calls["verifier"] > 0
    assert all(r["validation"]["method"] == "auto" and r["validated"] is False
               for r in result["questions"])
    assert check_golden(result["questions"], DOCUMENTS)["problems"] == []


def test_a_focus_that_matches_no_passage_stops_before_any_model_call(tmp_path):
    models = BriefModels()
    with pytest.raises(ValueError, match="No passage matches"):
        run(tmp_path, brief="Focus: quantum physics", models=models)
    assert sum(models.calls.values()) == 0


def passages(count, doc="a.md"):
    text = " ".join(["word"] * 60)
    return [{"id": f"{doc}@{n}", "doc_id": doc, "start": 0, "end": 1, "text": text}
            for n in range(count)]


def test_the_plan_takes_most_single_passage_seeds_from_the_focus():
    pool = passages(10)
    focus = {pool[0]["id"], pool[1]["id"]}
    plan = make_plan(pool, 20, mix={"fact": 1}, focus=focus)
    picked = [seed["passage"]["id"] for seed in plan["seeds"]]
    assert sum(item in focus for item in picked) >= 0.6 * len(picked)


def test_the_plan_never_seeds_from_a_skipped_passage():
    pool = passages(4) + passages(4, doc="b.md")
    skip = {p["id"] for p in pool if p["doc_id"] == "b.md"}
    plan = make_plan(pool, 20, skip=skip)
    seeded = [p["id"] for seed in plan["seeds"]
              for p in ([seed["passage"]] if "passage" in seed else seed["passages"])]
    assert seeded and not set(seeded) & skip
