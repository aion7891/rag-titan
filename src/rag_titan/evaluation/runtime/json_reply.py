"""
Get JSON out of a model's reply, whatever the model wraps around it.

    facts = ask_json(llm, FACTS_PROMPT, passage, required_keys=["statement", "quote"],
                     shape="list")

Models add words, code fences or (qwen3, deepseek) a <think>...</think> block around the JSON
they were asked for. ask_json() takes the first JSON value of the right shape, checks the keys,
and asks once more, saying what was wrong, before it gives up with a ModelReplyError. The
caller then drops that one candidate instead of stopping the whole run.
"""

import json
import re

THINK = re.compile(r"<think>.*?</think>", re.S | re.I)
FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S | re.I)
SHAPES = {"object": dict, "list": list}


def strip_thinking(text):
    """A reply without the <think>...</think> blocks some models write first."""
    return THINK.sub("", text).strip()


class ModelReplyError(ValueError):
    """A model did not give usable JSON, even after being told what was wrong."""

    def __init__(self, message, reply):
        super().__init__(message)
        self.reply = reply


def parse_json_reply(text, shape=None):
    """
    Return the first JSON value in a reply: inside a code fence if there is one, else anywhere.

    With a shape, the first value of that shape is returned, so a "[1]" in the words before an
    object is skipped; when the reply has none, the first value of any shape is (check_reply()
    then names the problem).

    Args:
        text: the model's reply.
        shape: None, "object" or "list".

    Raises:
        ValueError: when the reply holds no JSON value.
    """
    values = _json_values(strip_thinking(text))
    if not values:
        raise ValueError("the reply has no JSON")
    wanted = [value for value in values if shape and isinstance(value, SHAPES[shape])]
    return (wanted or values)[0]


def _json_values(text):
    """The top-level JSON values of the code fences, then of the whole text, in order."""
    decoder, values = json.JSONDecoder(), []
    for candidate in FENCE.findall(text) + [text]:
        start = 0
        while start < len(candidate):
            if candidate[start] in "{[":
                try:
                    value, end = decoder.raw_decode(candidate, start)
                    values.append(value)
                    start = end  # a value inside this one is not a reply of its own
                    continue
                except json.JSONDecodeError:
                    pass
            start += 1
    return values


def check_reply(value, required_keys=(), shape="object"):
    """Raise a ValueError naming what is wrong when the JSON value has the wrong shape or keys."""
    if shape not in SHAPES:
        raise ValueError(f"shape must be 'object' or 'list', got {shape!r}")
    if not isinstance(value, SHAPES[shape]):
        raise ValueError(f"the JSON must be a{'n' if shape == 'object' else ''} {shape}, "
                         f"got {type(value).__name__}")
    items = [value] if shape == "object" else value
    for number, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"item {number} must be a JSON object")
        missing = [key for key in required_keys if key not in item]
        if missing:
            where = "the object" if shape == "object" else f"item {number}"
            raise ValueError(f"{where} misses the keys {missing}")
    return value


def ask_json(llm, instructions, user_input, required_keys=(), shape="object"):
    """
    Ask a model for JSON and return it, checked; retry once with the problem explained.

    Args:
        llm: any BaseLLM (usually a CachedLLM).
        instructions: the system prompt; it should describe the JSON to return.
        user_input: the user message.
        required_keys: keys every object must have.
        shape: "object" for one JSON object, "list" for a list of objects.

    Raises:
        ModelReplyError: when both replies are unusable; .reply holds the last one.
    """
    prompt, reply = user_input, ""
    for attempt in range(2):
        reply = llm.ask(instructions, prompt)
        try:
            return check_reply(parse_json_reply(reply, shape), required_keys, shape)
        except ValueError as error:
            problem = str(error)
            prompt = (f"{user_input}\n\nYour last reply could not be used: {problem}. "
                      "Reply with the JSON only.")
    raise ModelReplyError(f"No usable JSON after 2 replies: {problem}", reply)
