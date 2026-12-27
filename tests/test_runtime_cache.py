"""Tests for CachedLLM: the reply cache, the call limit and threads (no model needed)."""

from concurrent.futures import ThreadPoolExecutor

import pytest
from runtime_fakes import Counting

from rag_titan.evaluation.runtime import (
    BudgetExhausted,
    CachedLLM,
    ModelUnavailable,
    ask_json,
    cache_key,
)
from rag_titan.llm import FunctionLLM

# ---- CachedLLM ----

def test_a_second_run_with_the_same_cache_file_makes_no_model_calls(tmp_path):
    path = tmp_path / "cache.sqlite"
    first = Counting('{"a": 1}')
    llm = CachedLLM(first.llm, path)
    assert llm.ask("i", "u") == '{"a": 1}' and llm.ask("i", "u") == '{"a": 1}'
    assert first.calls == 1 and llm.stats() == {"calls": 1, "cached": 1}
    llm.close()

    second = Counting("a different reply")
    again = CachedLLM(second.llm, path)
    assert again.ask("i", "u") == '{"a": 1}' and second.calls == 0
    assert again.stats() == {"calls": 0, "cached": 1}


def test_other_prompts_and_other_models_do_not_share_an_entry(tmp_path):
    path = tmp_path / "cache.sqlite"
    gemma = Counting("from gemma", model="gemma3:4b")
    llm = CachedLLM(gemma.llm, path)
    llm.ask("i", "one")
    llm.ask("i", "two")
    llm.ask("other instructions", "one")
    assert gemma.calls == 3

    qwen = Counting("from qwen", model="qwen3:4b")
    assert CachedLLM(qwen.llm, path).ask("i", "one") == "from qwen" and qwen.calls == 1
    assert cache_key("a", [{"role": "user", "content": "x"}]) != \
        cache_key("b", [{"role": "user", "content": "x"}])


def test_without_a_path_the_cache_lives_for_this_run_only():
    model = Counting("r")
    llm = CachedLLM(model.llm)
    llm.ask("i", "u")
    llm.ask("i", "u")
    assert model.calls == 1
    assert CachedLLM(model.llm).ask("i", "u") == "r" and model.calls == 2


def test_the_call_limit_stops_new_calls_but_still_serves_the_cache():
    model = Counting("r")
    llm = CachedLLM(model.llm, max_calls=2)
    llm.ask("i", "1")
    llm.ask("i", "2")
    assert llm.ask("i", "1") == "r"                      # cached: no call needed
    with pytest.raises(BudgetExhausted, match="limit of 2 model calls"):
        llm.ask("i", "3")
    assert model.calls == 2


def test_a_limit_of_zero_allows_only_cached_replies(tmp_path):
    path = tmp_path / "cache.sqlite"
    CachedLLM(Counting("stored").llm, path).ask("i", "u")
    replay = CachedLLM(Counting("never").llm, path, max_calls=0)
    assert replay.ask("i", "u") == "stored"
    with pytest.raises(BudgetExhausted):
        replay.ask("i", "new")


def test_many_threads_share_the_cache_safely():
    model = Counting("r")
    llm = CachedLLM(model.llm)
    with ThreadPoolExecutor(max_workers=8) as pool:
        replies = list(pool.map(lambda n: llm.ask("i", f"q{n % 10}"), range(200)))
    assert replies == ["r"] * 200
    # the same question asked at once by two threads is sent to the model only once
    assert model.calls == 10 and llm.stats() == {"calls": 10, "cached": 190}


def test_ask_json_and_the_cache_work_together(tmp_path):
    model = Counting("oops", '{"quote": "q"}')
    llm = CachedLLM(model.llm, tmp_path / "c.sqlite")
    assert ask_json(llm, "x", "y", ["quote"]) == {"quote": "q"}
    assert ask_json(llm, "x", "y", ["quote"]) == {"quote": "q"} and model.calls == 2


@pytest.mark.parametrize("value", [-1, 1.5, True, "10"])
def test_a_bad_limit_is_refused(value):
    with pytest.raises(ValueError, match="max_calls"):
        CachedLLM(Counting("r").llm, max_calls=value)


def test_tool_calls_are_not_cached():
    with pytest.raises(ValueError, match="plain replies only"):
        CachedLLM(Counting("r").llm).chat([{"role": "user", "content": "x"}], tools=[{}])


def test_a_failed_call_is_not_stored_and_a_waiting_thread_tries_again():
    attempts = []

    def flaky(messages):
        attempts.append(1)
        if len(attempts) == 1:
            raise ConnectionError("model down")
        return "ok"

    llm = CachedLLM(FunctionLLM(flaky))
    with pytest.raises(ModelUnavailable, match="could not answer: model down") as failed:
        llm.ask("i", "u")
    assert isinstance(failed.value.__cause__, ConnectionError)
    assert llm.ask("i", "u") == "ok" and len(attempts) == 2


def test_a_bug_in_the_model_code_is_not_hidden_as_an_unavailable_model():
    def broken(messages):
        return {}["content"]                 # a KeyError: a bug, not a failed call

    with pytest.raises(KeyError):
        CachedLLM(FunctionLLM(broken)).ask("i", "u")


def test_threads_asking_the_same_thing_at_once_wait_for_one_slow_call():
    import time
    calls = []

    def slow(messages):
        calls.append(1)
        time.sleep(0.2)                  # long enough that every thread arrives while it runs
        return "r"

    llm = CachedLLM(FunctionLLM(slow))
    with ThreadPoolExecutor(max_workers=8) as pool:
        replies = list(pool.map(lambda n: llm.ask("i", "same question"), range(8)))
    assert replies == ["r"] * 8 and len(calls) == 1
    assert llm.stats() == {"calls": 1, "cached": 7}
