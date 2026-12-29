"""
Tests for the judge's models: roles, local or cloud, digests, the notice and keys.

The keys here are fakes. .env is not read, so a real key on this machine is never used.
"""

import json

import pytest
from fake_ollama import fake_ollama  # noqa: F401  (the fixture)
from judge_fakes import fitting_reply
from test_judge_run import golden_set, project  # noqa: F401  (the fixture)

import rag_titan.config as config
from rag_titan import get_settings
from rag_titan.evaluation.judge import judge_golden
from rag_titan.evaluation.judge.inputs import check_roles
from rag_titan.evaluation.judge.models import (
    OPTIONS,
    cloud_notice,
    is_cloud,
    model_id,
    role_models,
)
from rag_titan.llm import AnthropicLLM, FunctionLLM, OllamaLLM, OpenAICompatibleLLM

ENV = ["LLM_PROVIDER", "LLM_MODEL", "LLM_BASE_URL", "LLM_API_KEY", "OPENAI_API_KEY",
       "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY", "HF_TOKEN", "OLLAMA_HOST",
       "OLLAMA_API_KEY"]
FAKE_KEY = "sk-fake-judge-key-123"


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.setattr(config, "load_dotenv", None)
    for name in ENV:
        monkeypatch.delenv(name, raising=False)


def test_the_defaults_are_two_local_models_and_the_judge_adjudicates():
    models = role_models(get_settings({"llm_provider": "ollama"}))
    assert [models[role].model for role in ("judge", "reviewer")] == ["gemma4:latest",
                                                                      "gemma3:4b"]
    assert models["adjudicator"] is models["judge"]
    assert all(isinstance(llm, OllamaLLM) and llm.options == OPTIONS for llm in models.values())


def test_each_role_takes_any_provider_with_its_own_key(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-own-key")
    monkeypatch.setenv("LLM_API_KEY", "main-key")
    models = role_models(get_settings({"llm_provider": "ollama"}), {
        "reviewer": ("Claude", None), "adjudicator": ("gemini", "gemini-2.5-flash")})
    assert isinstance(models["reviewer"], AnthropicLLM)
    assert models["reviewer"].api_key == FAKE_KEY
    assert isinstance(models["adjudicator"], OpenAICompatibleLLM)
    assert models["adjudicator"].api_key == "gemini-own-key"
    assert "main-key" not in repr([vars(llm) for llm in models.values()])


def test_one_model_with_two_roles_is_one_object():
    models = role_models(get_settings({}), {"adjudicator": (None, "gemma4:latest")})
    assert models["adjudicator"] is models["judge"]


@pytest.mark.parametrize("choices, words", [
    ({"reviewer": ("anthropic", None)}, "ANTHROPIC_API_KEY"),
    ({"judge": ("openai", None)}, "OPENAI_API_KEY"),
    ({"judge": ("nonsense", None)}, "Unknown judge provider"),
])
def test_a_missing_key_or_unknown_provider_fails_before_any_call(choices, words):
    with pytest.raises(ValueError, match=words):
        role_models(get_settings({"llm_provider": "ollama"}), choices)


def test_a_local_model_is_known_by_its_digest_and_sends_the_options(fake_ollama):  # noqa: F811
    fake_ollama.replies["/api/tags"] = (200, json.dumps({"models": [
        {"name": "gemma4:latest", "digest": "eb2177adf7641234"}]}))
    fake_ollama.replies["/api/chat"] = (200, json.dumps({"message": {"content": "hi"}}))
    llm = OllamaLLM("gemma4", host=fake_ollama.address, options=OPTIONS)
    assert model_id(llm) == "gemma4@eb2177adf764"
    llm.chat([{"role": "user", "content": "hello"}])
    assert fake_ollama.requests[-1]["body"]["options"] == OPTIONS
    with pytest.raises(ValueError, match="not pulled: run ollama pull gemma3:4b"):
        model_id(OllamaLLM("gemma3:4b", host=fake_ollama.address))


def test_a_plain_local_model_from_python_judges_with_the_options_too(monkeypatch):
    import rag_titan.evaluation.judge.inputs as inputs
    monkeypatch.setattr(inputs, "model_id", lambda llm: f"{llm.model}@x")
    judge, reviewer = OllamaLLM("gemma4:latest", host="http://h:1"), OllamaLLM("gemma3:4b")
    mine = OllamaLLM("qwen3:4b", options={"temperature": 0.5})
    raw, _ = check_roles(judge, reviewer, None)
    assert raw["judge"].options == OPTIONS and raw["judge"] is raw["adjudicator"]
    assert raw["judge"].host == judge.host and judge.options is None      # a copy
    assert check_roles(judge, mine, None)[0]["reviewer"] is mine           # its own options
    cloud = AnthropicLLM("claude-x", api_key="fake-key")
    assert check_roles(judge, cloud, None)[0]["reviewer"] is cloud


def test_an_unreachable_ollama_is_a_clear_error():
    with pytest.raises(ValueError, match="Could not reach Ollama"):
        model_id(OllamaLLM("gemma4", host="http://127.0.0.1:9"))


@pytest.mark.parametrize("llm, cloud", [
    (OllamaLLM("gemma4", host="http://localhost:11434"), False),
    (OllamaLLM("gpt-oss:20b-cloud", host="http://localhost:11434"), True),
    (OllamaLLM("gemma4", host="https://ollama.com"), True),
    (AnthropicLLM("claude-haiku-5-5", api_key="x"), True),
    (OpenAICompatibleLLM("m", base_url="http://127.0.0.1:1234/v1"), False),
    (FunctionLLM(lambda messages: "", model="f"), False),
])
def test_what_counts_as_cloud(llm, cloud):
    assert is_cloud(llm) is cloud
    assert (model_id(llm) == llm.model) if cloud or not isinstance(llm, OllamaLLM) else True


def test_the_notice_names_each_cloud_model_once_with_its_roles():
    claude = AnthropicLLM("claude-haiku-5-5", api_key="x")
    local = FunctionLLM(lambda messages: "", model="f")
    notice = cloud_notice({"judge": local, "reviewer": claude, "adjudicator": claude}, 10)
    assert "the passages it reads" in notice
    assert "claude-haiku-5-5 at api.anthropic.com (reviewer, adjudicator): up to 30 calls" in notice
    assert cloud_notice({"judge": local, "reviewer": local, "adjudicator": local}, 10) == ""


class CloudJudge(FunctionLLM):
    """A scripted judge that looks like a cloud model and holds a (fake) key."""

    def __init__(self, model):
        super().__init__(lambda messages: json.dumps(fitting_reply(messages)), model=model)
        self.base_url, self.api_key = "https://api.example.com/v1", FAKE_KEY


def test_a_cloud_run_prints_the_notice_once_and_writes_no_key(project, capsys):  # noqa: F811
    path, _ = project
    judge_golden(str(path), files=["docs"], judge=CloudJudge("cloud-a"),
                 reviewer=CloudJudge("cloud-b"), workspace="ws")
    out = capsys.readouterr().out
    assert out.count("Note: the golden judge sends") == 1 and "api.example.com" in out
    for written in path.parent.rglob("*"):
        if written.is_file():
            assert FAKE_KEY.encode() not in written.read_bytes(), written
    judge_golden(str(path), files=["docs"], judge=CloudJudge("cloud-a"),
                 reviewer=CloudJudge("cloud-b"), workspace="ws")
    assert "Note:" not in capsys.readouterr().out          # nothing to send: no notice
