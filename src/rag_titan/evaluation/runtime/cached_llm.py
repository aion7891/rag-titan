"""
A model wrapper that remembers every reply and counts real calls.

    llm = CachedLLM(OllamaLLM("gemma3:4b"), ".rag_titan_eval/cache.sqlite", max_calls=500)

Every reply is stored in a SQLite file (Python's own sqlite3, nothing to install), under a hash
of the model name and the exact messages. Asking the same thing again costs nothing: a run that
stopped resumes where it was, and a rerun gives the same golden set. max_calls is a hard limit
on real model calls; when it is reached, BudgetExhausted stops the work that asked for more.
It is safe to use from several threads: when two threads ask the same thing at once, the second
waits for the first one's reply instead of calling the model again. A call that fails (the server
is down, the network or the key is refused) raises ModelUnavailable, so a run can stop cleanly
and keep what it finished; the replies already stored are not lost.
"""

import hashlib
import json
import threading
from datetime import datetime, timezone

from rag_titan.llm.base_llm import BaseLLM


class BudgetExhausted(RuntimeError):
    """The limit of real model calls is reached."""


class ModelUnavailable(RuntimeError):
    """A real model call failed (server down, network, key refused): stop, keep what is done."""


# What a failed call raises: every rag-titan model turns its HTTP errors into RuntimeError.
# A bug (KeyError, AssertionError, ...) is not one of these, so it still shows as a bug.
CALL_ERRORS = (RuntimeError, OSError)


def cache_key(model, messages):
    """A stable key for one conversation with one model: roles and texts count, nothing else."""
    plain = [{"role": message["role"], "content": message["content"]} for message in messages]
    text = json.dumps({"model": model, "messages": plain}, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class CachedLLM(BaseLLM):
    """
    Wraps any rag-titan LLM with a reply cache and a call limit.

    Args:
        llm: the model to call (OllamaLLM, AnthropicLLM, FunctionLLM, ...).
        path: the SQLite file of the cache; None keeps it in memory for this run only.
        max_calls: the most real calls this wrapper may make; None means no limit.
    """

    def __init__(self, llm, path=None, max_calls=None):
        if max_calls is not None and (not isinstance(max_calls, int) or
                                      isinstance(max_calls, bool) or max_calls < 0):
            raise ValueError(f"max_calls must be a whole number of 0 or more, got {max_calls!r}")
        super().__init__(llm.model)
        self.llm, self.max_calls = llm, max_calls
        self.calls = self.cached = 0
        self._lock = threading.Lock()
        self._pending = {}                        # key -> Event of a call in progress
        # Imported here, so the package still imports where sqlite3 is missing (the browser).
        import sqlite3

        self._db = sqlite3.connect(str(path) if path else ":memory:", check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS replies (key TEXT PRIMARY KEY, model TEXT, "
                         "reply TEXT, created TEXT)")
        self._db.commit()

    def chat(self, messages, tools=None):
        """Return the stored reply, or ask the model (within the limit) and store its reply."""
        if tools:
            raise ValueError("CachedLLM stores plain replies only, not tool calls")
        key = cache_key(self.model, messages)
        stored, done = self._claim(key)
        if stored is not None:
            return _message(stored)
        reply = None
        try:
            reply = self.llm.chat(messages)["content"]
        except CALL_ERRORS as error:
            raise ModelUnavailable(f"The model {self.model} could not answer: {error}") from error
        finally:
            with self._lock:
                if reply is not None:
                    self._db.execute("INSERT OR REPLACE INTO replies VALUES (?, ?, ?, ?)",
                                     (key, self.model, reply,
                                      datetime.now(timezone.utc).isoformat(timespec="seconds")))
                    self._db.commit()
                self._pending.pop(key)
            done.set()
        return _message(reply)

    def _claim(self, key):
        """
        Return (the stored reply, None), or (None, an Event) when this thread must call the model.

        A thread that finds the same call in progress waits for it, then looks again.
        """
        while True:
            with self._lock:
                row = self._db.execute("SELECT reply FROM replies WHERE key = ?", (key,)).fetchone()
                if row:
                    self.cached += 1
                    return row[0], None
                waiting = self._pending.get(key)
                if waiting is None:
                    if self.max_calls is not None and self.calls >= self.max_calls:
                        raise BudgetExhausted(f"The limit of {self.max_calls} model calls "
                                              "is reached")
                    self.calls += 1
                    done = self._pending[key] = threading.Event()
                    return None, done
            waiting.wait()

    def stats(self):
        """Return {"calls": real model calls, "cached": replies served from the cache}."""
        return {"calls": self.calls, "cached": self.cached}

    def close(self):
        """Close the cache file."""
        self._db.close()

    def tool_result_message(self, tool_call, result):
        """Not used: tool calls are not cached."""
        return self.llm.tool_result_message(tool_call, result)


def _message(text):
    """A reply in the shape BaseLLM.chat returns."""
    return {"content": text, "tool_calls": [], "message": {"role": "assistant", "content": text}}
