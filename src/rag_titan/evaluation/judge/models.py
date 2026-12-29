"""
The models of the golden judge: one per role, each local or cloud.

    models = role_models(get_settings(), {"reviewer": ("anthropic", None)})
    # {"judge": gemma4:latest (Ollama), "reviewer": Claude's default model}

| role | default | what it does |
|---|---|---|
| judge | gemma4:latest (Ollama) | labels every record (judge A) |
| reviewer | gemma3:4b (Ollama) | the same, blind: never sees the judge's labels (judge B) |
| adjudicator | the judge | decides only what the two disagree on |

A local Ollama model gets OPTIONS: temperature 0 and a fixed seed, so a rerun gives the same
labels, and room for the passages a judge reads. A cloud model reads only its own key variable
(see verifier_llm.py). model_id() adds a local model's digest to its name, so an updated model
judges again instead of reusing the old replies.
"""

import urllib.parse

from rag_titan.llm.ollama_http import get_json
from rag_titan.llm.ollama_llm import OllamaLLM
from rag_titan.providers import PROVIDERS, provider_name
from rag_titan.verifier_llm import build_verifier_llm

ROLES = ("judge", "reviewer", "adjudicator")
DEFAULTS = {"judge": "gemma4:latest", "reviewer": "gemma3:4b"}
OPTIONS = {"temperature": 0, "seed": 0, "num_ctx": 8192}
LOCAL_HOSTS = ("localhost", "127.0.0.1", "::1")


def role_models(settings, choices=None):
    """
    Build the model of each role; the adjudicator is the judge unless it is chosen.

    Args:
        settings: the dict from get_settings(), for OLLAMA_HOST and the main provider.
        choices: {role: (provider or None, model or None)}; a missing provider is Ollama.

    Returns:
        {"judge": llm, "reviewer": llm, "adjudicator": llm}: one object per model, so a
        model with two roles counts its calls once.
    """
    choices, built, models = choices or {}, {}, {}
    for role in ROLES:
        provider, model = choices.get(role) or (None, None)
        if role == "adjudicator" and not provider and not model:
            models[role] = models["judge"]
            continue
        name = provider_name(provider or "ollama")
        if name not in PROVIDERS:
            raise ValueError(f"Unknown {role} provider: {provider!r}. Use one of: "
                             f"{', '.join(PROVIDERS)}")
        model = model or (DEFAULTS.get(role, DEFAULTS["judge"]) if name == "ollama"
                          else PROVIDERS[name].get("chat"))
        if not model:
            raise ValueError(f"{PROVIDERS[name]['service']} has no default model: name one "
                             f"with --{role}-model")
        if (name, model) not in built:
            built[name, model] = _build(settings, name, model)
        models[role] = built[name, model]
    return models


def steady(llm):
    """
    The model as a judge needs it: a local Ollama model without options gets a copy with
    OPTIONS (temperature 0, a fixed seed), so a Python run is as repeatable as the CLI's.

    Args:
        llm: a rag-titan chat model; one with its own options, or another provider, is kept.
    """
    if isinstance(llm, OllamaLLM) and llm.options is None:
        return OllamaLLM(llm.model, host=llm.host, think=llm.think, options=OPTIONS)
    return llm


def _build(settings, name, model):
    """One model: Ollama with OPTIONS, any other provider with its own key only."""
    if name == "ollama":
        return OllamaLLM(model, host=settings["ollama_host"], options=OPTIONS)
    return build_verifier_llm(settings, provider=name, model=model)


def model_id(llm):
    """
    The name a model is known by in the cache and the outputs: "gemma4:latest@eb2177adf764"
    for a local Ollama model (its digest), the model name for any other.

    Args:
        llm: a rag-titan chat model.
    """
    if not isinstance(llm, OllamaLLM) or is_cloud(llm):
        return llm.model
    try:
        pulled = get_json(llm.host, "/api/tags").get("models") or []
    except RuntimeError as error:
        raise ValueError(str(error)) from error
    for item in pulled:
        if item.get("name") in (llm.model, f"{llm.model}:latest") and item.get("digest"):
            return f"{llm.model}@{item['digest'][:12]}"
    raise ValueError(f"The Ollama model {llm.model} is not pulled: run ollama pull {llm.model}")


def is_cloud(llm):
    """True when the model runs on another computer: the records and passages are sent there."""
    if isinstance(llm, OllamaLLM):
        # "gpt-oss:20b-cloud" and "minimax-m2:cloud" run on Ollama's servers
        return not _local(llm.host) or str(llm.model).endswith("cloud")
    address = getattr(llm, "base_url", None)
    return bool(address) and not _local(address)


def cloud_notice(models, records):
    """
    The one notice printed before the first cloud call, or "" when every model is local.

    Args:
        models: {role: llm} of the run.
        records: how many records will be judged.
    """
    lines = []
    for llm in {id(llm): llm for llm in models.values()}.values():
        roles = [role for role in ROLES if models.get(role) is llm]
        if is_cloud(llm) and records:
            # judge and reviewer: a reply and at most one follow-up; adjudicator: one
            calls = records * sum(1 if role == "adjudicator" else 2 for role in roles)
            lines.append(f"  {llm.model} at {_where(llm)} ({', '.join(roles)}): "
                         f"up to {calls} calls")
    if not lines:
        return ""
    return "\n".join(["Note: the golden judge sends each record's question, expected answer "
                      "and the passages it reads (up to 20) to:", *lines])


def _local(address):
    """True for an address on this computer."""
    host = urllib.parse.urlsplit(address if "://" in address else f"http://{address}").hostname
    return host in LOCAL_HOSTS or str(host).startswith("127.")


def _where(llm):
    """The host a model is reached at."""
    address = getattr(llm, "host", None) or getattr(llm, "base_url", "") or ""
    return urllib.parse.urlsplit(address).hostname or "its service"
