"""A counting fake model for the runtime tests."""

import threading

from rag_titan.llm import FunctionLLM


class Counting:
    """A fake model: replies from a list (the last one repeats) and counts its calls."""

    def __init__(self, *replies, model="fake"):
        self.replies, self.calls, self.prompts = list(replies), 0, []
        self.lock = threading.Lock()
        self.llm = FunctionLLM(self.reply, model=model)

    def reply(self, messages):
        with self.lock:
            self.calls += 1
            self.prompts.append(messages[-1]["content"])
            return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
