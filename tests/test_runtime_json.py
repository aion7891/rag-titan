"""Tests for getting checked JSON out of model replies: parse_json_reply() and ask_json()."""

import pytest
from runtime_fakes import Counting

from rag_titan.evaluation.runtime import ModelReplyError, ask_json, parse_json_reply

# ---- parse_json_reply ----

@pytest.mark.parametrize("reply, value", [
    ('{"a": 1}', {"a": 1}),
    ('Sure! Here it is: {"a": 1} Hope it helps.', {"a": 1}),
    ('```json\n[{"a": 1}]\n```', [{"a": 1}]),
    ('```\n{"a": 1}\n```', {"a": 1}),
    ('<think>maybe {wrong} or [1,</think>\n{"a": 1}', {"a": 1}),
    ('Thinking about {it}... then {"a": 1}', {"a": 1}),
    ('noise ``` not json ``` {"a": [1, 2]}', {"a": [1, 2]}),
])
def test_the_first_json_value_is_found_whatever_surrounds_it(reply, value):
    assert parse_json_reply(reply) == value


@pytest.mark.parametrize("reply", ["no json here", "{not: json}", "", "<think>{\"a\": 1}</think>"])
def test_a_reply_without_json_is_an_error(reply):
    with pytest.raises(ValueError, match="no JSON"):
        parse_json_reply(reply)


# ---- ask_json ----

def test_ask_json_returns_checked_json_on_the_first_good_reply():
    model = Counting('[{"statement": "s", "quote": "q"}]')
    facts = ask_json(model.llm, "extract", "passage", ["statement", "quote"], shape="list")
    assert facts == [{"statement": "s", "quote": "q"}] and model.calls == 1


def test_ask_json_retries_once_and_says_what_was_wrong():
    model = Counting('{"statement": "s"}', '{"statement": "s", "quote": "q"}')
    value = ask_json(model.llm, "extract", "passage", ["statement", "quote"])
    assert value["quote"] == "q" and model.calls == 2
    assert "misses the keys ['quote']" in model.prompts[1]
    assert model.prompts[1].startswith("passage")


def test_ask_json_gives_up_after_two_bad_replies_with_the_last_reply():
    model = Counting("I cannot help.", "Still no.")
    with pytest.raises(ModelReplyError, match="No usable JSON after 2 replies") as error:
        ask_json(model.llm, "extract", "passage", ["quote"])
    assert error.value.reply == "Still no." and model.calls == 2


@pytest.mark.parametrize("reply, shape, words", [
    ('[{"a": 1}]', "object", "must be an object"),
    ('{"a": 1}', "list", "must be a list"),
    ('[1, 2]', "list", "item 1 must be a JSON object"),
    ('[{"a": 1}, {"b": 2}]', "list", "item 2 misses the keys ['a']"),
])
def test_wrong_shapes_and_keys_are_explained_to_the_model(reply, shape, words):
    model = Counting(reply)
    with pytest.raises(ModelReplyError, match="2 replies"):
        ask_json(model.llm, "x", "y", ["a"], shape=shape)
    assert words in model.prompts[1]


def test_an_unknown_shape_is_a_programming_error():
    from rag_titan.evaluation.runtime import check_reply
    with pytest.raises(ValueError, match="shape must be"):
        check_reply({}, shape="table")


def test_json_in_a_code_fence_wins_over_an_example_before_it():
    reply = 'For example {"quote": "x"} is the format.\n```json\n{"quote": "real"}\n```'
    assert parse_json_reply(reply) == {"quote": "real"}
