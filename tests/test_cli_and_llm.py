from datetime import date, timedelta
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


LEAVE = "Annual leave policy: staff receive twenty days of annual leave per year."


def test_cli_without_a_model_still_finds_passages(cli_env, capsys):
    doc = cli_env / "leave.txt"
    doc.write_text(LEAVE)

    assert main(["project", "new", "Work"]) == 0
    assert main(["add", str(doc)]) == 0
    assert main(["ask", "How", "many", "days", "of", "annual", "leave?"]) == 0

    out = capsys.readouterr().out
    assert "not reachable" in out
    assert "[1] leave.txt" in out


def test_cli_list_empty_and_status(cli_env, capsys):
    assert main(["project", "list"]) == 0
    assert main(["project", "new", "Work"]) == 0
    assert main(["list"]) == 0
    assert main(["status"]) == 1
    out = capsys.readouterr().out
    assert "No projects yet" in out and "has no documents yet" in out
    assert "Ollama (local) is not reachable" in out


def test_cli_with_no_project_says_to_create_one(cli_env, capsys):
    assert main(["list"]) == 1
    assert "no projects yet" in capsys.readouterr().out.lower()


def test_cli_with_several_projects_says_to_choose_one(cli_env, capsys):
    main(["project", "new", "Work"])
    main(["project", "new", "Home"])
    capsys.readouterr()

    assert main(["list"]) == 1
    out = capsys.readouterr().out
    assert "choose one with --project" in out and "Work" in out and "Home" in out

    assert main(["--project", "home", "list"]) == 0
    assert "'Home' has no documents yet" in capsys.readouterr().out


def test_cli_project_new_rejects_duplicates_and_delete_keeps_files(cli_env, capsys):
    doc = cli_env / "leave.txt"
    doc.write_text(LEAVE)
    assert main(["project", "new", "Work"]) == 0
    assert main(["project", "new", "work"]) == 1
    assert main(["add", str(doc)]) == 0
    assert main(["project", "delete", "Work"]) == 0
    assert main(["project", "delete", "Work"]) == 1
    assert doc.read_text() == LEAVE
    assert "Your files were not touched" in capsys.readouterr().out


def test_cli_folder_add_indexes_the_folder_and_list_shows_it(cli_env, capsys):
    folder = cli_env / "docs"
    folder.mkdir()
    (folder / "leave.txt").write_text(LEAVE)
    (folder / "passport-details.txt").write_text("Passport number 123456789.")
    (folder / ".env").write_text("KEY=1")
    main(["project", "new", "Work"])
    capsys.readouterr()

    assert main(["folder", "add", str(folder), "--yes"]) == 0
    out = capsys.readouterr().out
    assert "look personal and will be left out" in out and "1 added" in out

    assert main(["list"]) == 0
    listing = capsys.readouterr().out
    assert "leave.txt" in listing and "passport" not in listing and ".env" not in listing

    assert main(["folder", "list"]) == 0
    assert str(folder.resolve()) in capsys.readouterr().out

    (folder / "expenses.txt").write_text("Expense claims for client travel must be submitted within thirty days.")
    assert main(["sync"]) == 0
    assert "1 added" in capsys.readouterr().out


def test_cli_folder_add_can_include_personal_files(cli_env, capsys):
    folder = cli_env / "docs"
    folder.mkdir()
    (folder / "passport-details.txt").write_text("Passport number 123456789.")
    main(["project", "new", "Work"])

    assert main(["folder", "add", str(folder), "--yes", "--include-personal"]) == 0
    main(["list"])
    assert "passport-details.txt" in capsys.readouterr().out


def test_cli_folder_add_without_confirmation_is_cancelled(cli_env, capsys, monkeypatch):
    folder = cli_env / "docs"
    folder.mkdir()
    (folder / "leave.txt").write_text(LEAVE)
    main(["project", "new", "Work"])
    monkeypatch.setattr("builtins.input", lambda prompt: "n")

    assert main(["folder", "add", str(folder)]) == 1
    assert "Cancelled" in capsys.readouterr().out
    main(["folder", "list"])
    assert "No folders yet" in capsys.readouterr().out


def test_cli_folder_remove_removes_its_documents(cli_env, capsys):
    folder = cli_env / "docs"
    folder.mkdir()
    (folder / "leave.txt").write_text(LEAVE)
    main(["project", "new", "Work"])
    main(["folder", "add", str(folder), "--yes"])
    capsys.readouterr()

    assert main(["folder", "remove", str(folder.resolve())]) == 0
    assert "1 documents" in capsys.readouterr().out


def test_cli_dates_lists_upcoming_dates(cli_env, capsys):
    soon = date.today() + timedelta(days=10)
    doc = cli_env / "policy.txt"
    doc.write_text(f"The policy renews on {soon.isoformat()}. An old claim was filed on 3 March 2020.")
    main(["project", "new", "Work"])
    main(["add", str(doc)])
    capsys.readouterr()

    assert main(["dates"]) == 0
    out = capsys.readouterr().out
    assert f"{soon:%d %b %Y}" in out and "policy renews" in out and "2020" not in out


def test_cli_samples_creates_both_sample_projects(cli_env, capsys):
    assert main(["samples"]) == 0
    out = capsys.readouterr().out
    assert "Home (sample): 7 documents" in out and "Lumen Desk (sample): 8 documents" in out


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


# --- OpenAI-compatible adapter (a fake client records the request) --------------------------------

class FakeOpenAI:
    def __init__(self):
        self.calls = []
        chunk = SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Twenty days [1]."))])
        create = lambda **kw: (self.calls.append(kw), iter([chunk]))[1]
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=create))


def openai_compatible(provider, model):
    llm = LLM(ModelConfig(provider, model, api_key="sk-test"))
    llm._client = FakeOpenAI()
    return llm


def test_ollama_keeps_the_model_loaded_and_caps_the_answer():
    llm = openai_compatible("ollama", "gemma3:4b")
    assert llm.complete("prompt") == "Twenty days [1]."
    request = llm._client.calls[0]
    assert request["temperature"] == 0 and request["max_tokens"] > 100
    assert request["extra_body"] == {"keep_alive": "30m"}  # not Ollama's 5 minutes: a reload costs seconds


def test_hosted_providers_keep_their_own_defaults():
    llm = openai_compatible("openai", "gpt-4.1-mini")
    llm.complete("prompt")
    request = llm._client.calls[0]
    assert not {"temperature", "max_tokens", "extra_body"} & set(request)
