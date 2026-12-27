"""
Tests for build_verifier_llm() and `rag-titan golden --verifier-provider`.

The keys here are fakes. .env is not read, so a real key on this machine is never used.
"""

import pytest
from generate_fakes import DOCUMENTS, Models

import rag_titan.cli_golden_generate as cli_generate
import rag_titan.config as config
from rag_titan import cli, get_settings
from rag_titan.llm import AnthropicLLM, OllamaLLM, OpenAICompatibleLLM
from rag_titan.verifier_llm import build_verifier_llm

ENV = ["LLM_PROVIDER", "LLM_MODEL", "LLM_BASE_URL", "LLM_API_KEY", "OPENAI_API_KEY",
       "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY", "HF_TOKEN", "OLLAMA_HOST"]
WRITER_KEY, WRITER_URL = "writer-gateway-key", "https://gateway.example.com/v1"


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.setattr(config, "load_dotenv", None)
    for name in ENV:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def writer_gateway(monkeypatch):
    """The writer runs on OpenAI through a gateway with its own key and address."""
    monkeypatch.setenv("LLM_API_KEY", WRITER_KEY)
    monkeypatch.setenv("LLM_BASE_URL", WRITER_URL)
    return get_settings({"llm_provider": "openai", "llm_model": "gpt-5-mini"})


def test_no_provider_and_no_model_lets_the_writer_check_itself():
    settings = get_settings({"llm_provider": "ollama"})
    assert build_verifier_llm(settings) is None
    assert build_verifier_llm(settings, model="qwen3:4b").model == "qwen3:4b"


@pytest.mark.parametrize("provider, url, key", [
    ("openrouter", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    ("gemini", "https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY"),
])
def test_another_provider_never_gets_the_writer_s_key_or_address(monkeypatch, writer_gateway,
                                                                 provider, url, key):
    monkeypatch.setenv(key, "checker-own-key")
    checker = build_verifier_llm(writer_gateway, provider=provider)
    assert isinstance(checker, OpenAICompatibleLLM)
    assert (checker.base_url, checker.api_key) == (url, "checker-own-key")
    assert WRITER_KEY not in repr(vars(checker)) and WRITER_URL not in repr(vars(checker))


def test_claude_checks_with_its_own_key_and_default_model(monkeypatch, writer_gateway):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "claude-own-key")
    checker = build_verifier_llm(writer_gateway, provider="Claude")
    assert isinstance(checker, AnthropicLLM) and checker.model == "claude-haiku-5-5"
    assert checker.api_key == "claude-own-key" and checker.base_url == "https://api.anthropic.com/v1"


def test_a_missing_key_stops_before_any_call_and_names_the_variable(writer_gateway):
    with pytest.raises(ValueError, match="set the ANTHROPIC_API_KEY"):
        build_verifier_llm(writer_gateway, provider="anthropic")
    with pytest.raises(ValueError, match="set the OPENROUTER_API_KEY"):
        build_verifier_llm(writer_gateway, provider="openrouter")


def test_the_writer_s_own_provider_keeps_its_gateway(writer_gateway):
    checker = build_verifier_llm(writer_gateway, provider="openai", model="gpt-5")
    assert (checker.model, checker.base_url, checker.api_key) == ("gpt-5", WRITER_URL, WRITER_KEY)


def test_a_local_or_ollama_cloud_checker_needs_no_key(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:11434")
    settings = get_settings({"llm_provider": "anthropic"})
    checker = build_verifier_llm(settings, provider="ollama", model="gpt-oss:120b-cloud")
    assert isinstance(checker, OllamaLLM) and checker.model == "gpt-oss:120b-cloud"
    local = build_verifier_llm(settings, provider="lmstudio", model="qwen3-8b")
    assert (local.base_url, local.api_key) == ("http://localhost:1234/v1", None)


@pytest.mark.parametrize("provider, model, words", [
    ("mistery", None, "Unknown verifier provider: 'mistery'"),
    ("vllm", None, "vLLM has no default model: name one with --verifier-model"),
    ("openai_compatible", "m", "has no fixed address"),
])
def test_bad_verifier_choices_are_refused_clearly(provider, model, words):
    settings = get_settings({"llm_provider": "ollama"})
    with pytest.raises(ValueError, match=words):
        build_verifier_llm(settings, provider=provider, model=model)


def test_the_cli_refuses_a_cloud_checker_without_its_key(tmp_path, monkeypatch):
    monkeypatch.setattr(cli_generate, "build_llm", lambda settings: Models().writer)
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "it.md").write_text(DOCUMENTS["it.md"], encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        cli.main(["golden", "--files", str(tmp_path / "docs"), "--size", "2",
                  "--verifier-provider", "openai", "--output", str(tmp_path / "g.json")])
    assert "OpenAI needs an API key: set the OPENAI_API_KEY" in str(error.value)
    assert not (tmp_path / "g.json").exists()
