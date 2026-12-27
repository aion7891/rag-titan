"""
The checking model of a golden set, from the same provider or another one.

A different model checks better than the writer checking itself; one from
another company checks best. Write with a free local model, check with Claude:

    rag-titan golden --files docs/ --size 50 --verifier-provider anthropic

A checker from another provider uses only that provider's own key variable
(ANTHROPIC_API_KEY, OPENAI_API_KEY, ...) and its default address. LLM_API_KEY and
LLM_BASE_URL belong to the main provider, so they never reach the checker's service.

Example:
    from rag_titan import get_settings
    from rag_titan.verifier_llm import build_verifier_llm

    checker = build_verifier_llm(get_settings(), provider="openai", model="gpt-5-mini")
"""

from rag_titan.factory import LLM_PROVIDERS, build_llm
from rag_titan.llm.anthropic_llm import AnthropicLLM
from rag_titan.llm.ollama_llm import OllamaLLM
from rag_titan.llm.openai_compatible_llm import OpenAICompatibleLLM
from rag_titan.providers import (
    OPENAI_COMPATIBLE,
    PROVIDERS,
    own_connection,
    own_key,
    provider_name,
)


def build_verifier_llm(settings, provider=None, model=None):
    """
    Build the checking model, or None to let the writer check its own questions.

    Args:
        settings: the dict from get_settings(); its LLM_PROVIDER is the writer's.
        provider: the checker's provider, for example "anthropic" or "openai".
            None, or the writer's own provider, builds it like the writer.
        model: the checker's model. None uses the provider's default chat model.

    Returns:
        A chat model, or None when neither provider nor model is given.
    """
    if not provider:
        return build_llm(settings, model=model) if model else None
    name = provider_name(provider)
    if name not in PROVIDERS:
        raise ValueError(f"Unknown verifier provider: {provider!r}. "
                         f"Use one of: {', '.join(LLM_PROVIDERS)}")
    if name == provider_name(settings["llm_provider"]):
        return build_llm(settings, model=model)
    model = model or PROVIDERS[name].get("chat")
    if not model:
        raise ValueError(f"{PROVIDERS[name]['service']} has no default model: "
                         "name one with --verifier-model")
    return other_provider_llm(name, model, settings)


def other_provider_llm(name, model, settings):
    """
    A chat model of a provider that is not the writer's, with its own key only.

    Args:
        name: the provider's real name (see providers.provider_name).
        model: the model to use.
        settings: the dict from get_settings(), read for OLLAMA_HOST only.
    """
    if name == "ollama":
        return OllamaLLM(model, host=settings["ollama_host"])
    if name == "anthropic":
        return AnthropicLLM(model, api_key=own_key(name))
    if name in OPENAI_COMPATIBLE:
        return OpenAICompatibleLLM(model, **own_connection(name))
    raise ValueError(f"Unknown verifier provider: {name!r}")
