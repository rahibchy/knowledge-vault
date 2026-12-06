from types import SimpleNamespace

import pytest

import knowledge_vault.vault as vault_module
from knowledge_vault.__main__ import main
from knowledge_vault.llm import LLM, PROVIDERS, ModelConfig
from conftest import FakeEmbedder


@pytest.fixture
def cli_env(tmp_path, monkeypatch):
    monkeypatch.setenv("KV_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("KV_LLM_PROVIDER", "ollama")
    monkeypatch.setenv("KV_LLM_BASE_URL", "http://127.0.0.1:9/v1")  # nothing listens here
    monkeypatch.setattr(vault_module, "MiniLMEmbedder", FakeEmbedder)
    for name in ("KV_LLM_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GROQ_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    return tmp_path


def test_cli_without_a_model_still_finds_passages(cli_env, capsys):
    doc = cli_env / "leave.txt"
    doc.write_text("Annual leave policy: staff receive twenty days of annual leave per year.")

    assert main(["add", str(doc)]) == 0
    assert main(["ask", "How", "many", "days", "of", "annual", "leave?"]) == 0

    out = capsys.readouterr().out
    assert "not reachable" in out
    assert "[1] leave.txt" in out


def test_cli_list_empty_and_status(cli_env, capsys):
    assert main(["list"]) == 0
    assert main(["status"]) == 1
    out = capsys.readouterr().out
    assert "The vault is empty" in out and "Ollama (local) is not reachable" in out


def test_cli_can_switch_provider_and_reads_the_key_from_the_environment(cli_env, capsys, monkeypatch):
    assert main(["--provider", "anthropic", "status"]) == 1
    assert "needs an API key" in capsys.readouterr().out

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    assert main(["--provider", "anthropic", "--model", "claude-haiku-5-5", "status"]) == 0
    assert "claude-haiku-5-5 via Anthropic (Claude)" in capsys.readouterr().out


# --- status messages ------------------------------------------------------------------------------

@pytest.mark.parametrize("config, ready, says", [
    (ModelConfig("groq", "llama-3.1-8b-instant"), False, "needs an API key"),
    (ModelConfig("groq", "llama-3.1-8b-instant", api_key="k"), True, "Using llama-3.1-8b-instant via Groq"),
    (ModelConfig("openai", "", api_key="k"), False, "Choose a model"),
    (ModelConfig("custom", "my-model"), False, "base URL"),
    (ModelConfig("custom", "my-model", base_url="http://example.test/v1"), True, "Using my-model"),
    (ModelConfig("nonsense", "x"), False, "Unknown provider"),
])
def test_status(config, ready, says):
    status = LLM(config).status()
    assert status.ready is ready and says in status.message


def test_local_model_must_be_installed(monkeypatch):
    import knowledge_vault.llm as llm_module

    monkeypatch.setattr(llm_module, "_probe", lambda url: None)
    monkeypatch.setattr(LLM, "list_models", lambda self: ["llama3.2:latest", "mistral:7b"])

    assert LLM(ModelConfig("ollama", "llama3.2")).status().ready          # bare name means :latest
    assert LLM(ModelConfig("ollama", "mistral:7b")).status().ready
    missing = LLM(ModelConfig("ollama", "mistral")).status()              # mistral:latest isn't installed
    assert not missing.ready and "ollama pull mistral" in missing.message


def test_every_provider_has_a_label_and_kind():
    for key, provider in PROVIDERS.items():
        assert provider.label and provider.kind in {"openai", "anthropic"}, key


# --- Claude adapter (no network: a fake Anthropic client records the request) ---------------------

class FakeClaudeStream:
    def __init__(self, stop_reason="end_turn"):
        self.text_stream = iter(["Twenty ", "days [1]."])
        self.stop_reason = stop_reason

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_final_message(self):
        return SimpleNamespace(stop_reason=self.stop_reason)


class FakeAnthropic:
    def __init__(self, stop_reason="end_turn"):
        self.calls = []
        record = lambda kind: lambda **kw: (self.calls.append((kind, kw)), FakeClaudeStream(stop_reason))[1]
        self.messages = SimpleNamespace(stream=record("messages"))
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=record("beta")))


def claude(model, client):
    llm = LLM(ModelConfig("anthropic", model, api_key="sk-test"))
    llm._client = client
    return llm


def test_claude_streams_text_with_server_side_fallback_on_supported_models():
    client = FakeAnthropic()
    assert claude("claude-opus-5-5", client).complete("prompt") == "Twenty days [1]."

    kind, request = client.calls[0]
    assert kind == "beta" and request["fallbacks"] == "default"
    assert request["betas"] == ["server-side-fallback-2026-07-01"]
    assert "temperature" not in request and request["system"]


def test_claude_models_without_fallback_use_the_plain_endpoint():
    client = FakeAnthropic()
    claude("claude-haiku-5-5", client).complete("prompt")
    kind, request = client.calls[0]
    assert kind == "messages" and "fallbacks" not in request


def test_claude_refusal_is_reported():
    text = claude("claude-opus-5-5", FakeAnthropic(stop_reason="refusal")).complete("prompt")
    assert text.endswith("(The model declined to answer this question.)")


# --- keys never cross providers -------------------------------------------------------------------

def test_generic_key_only_goes_to_the_configured_provider(monkeypatch):
    from knowledge_vault.config import api_key_from_env

    monkeypatch.setenv("KV_LLM_PROVIDER", "groq")
    monkeypatch.setenv("KV_LLM_API_KEY", "groq-key")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")

    assert api_key_from_env("groq") == "groq-key"
    assert api_key_from_env("anthropic") == ""          # not the Groq key
    assert api_key_from_env("openai") == "openai-key"   # its own variable
    assert api_key_from_env("custom") == ""             # never sent to a typed-in URL


# --- missing native libraries give an instruction, not a traceback --------------------------------

def test_missing_visual_cpp_runtime_is_explained():
    from knowledge_vault.store import SetupError, require_native_libraries

    def importer(name):
        raise ImportError("DLL load failed while importing onnxruntime_pybind11_state: The specified module could not be found.")

    with pytest.raises(SetupError, match=r"Visual C\+\+ Redistributable"):
        require_native_libraries(importer)


def test_missing_package_is_explained(monkeypatch):
    import sys

    from knowledge_vault.store import SetupError, require_native_libraries

    monkeypatch.setitem(sys.modules, "chromadb", None)
    with pytest.raises(SetupError, match="pip install -r requirements.txt"):
        require_native_libraries()
