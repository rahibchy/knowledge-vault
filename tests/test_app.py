"""The web app renders every view without errors, in normal and demo mode (headless, fake models)."""

from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import knowledge_vault.vault as vault_module
from conftest import FakeEmbedder

APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture
def app_env(tmp_path, monkeypatch):
    monkeypatch.setenv("KV_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("KV_LLM_PROVIDER", "ollama")
    monkeypatch.setenv("KV_LLM_BASE_URL", "http://127.0.0.1:9/v1")  # no model: search-only mode
    monkeypatch.setattr(vault_module, "MiniLMEmbedder", FakeEmbedder)
    return tmp_path


def run(view=None, **state) -> AppTest:
    st.cache_resource.clear()  # the app caches its vault; each test has its own data folder
    st.cache_data.clear()
    at = AppTest.from_file(APP, default_timeout=60)
    for key, value in state.items():
        at.session_state[key] = value
    if view:
        at.session_state["view"] = view
    return at.run()


def text(at: AppTest) -> str:
    return " ".join(str(e.value) for e in [*at.markdown, *at.caption, *at.title, *at.info, *at.warning, *at.success])


def test_first_run_offers_a_project_or_the_samples(app_env):
    at = run()
    assert not at.exception
    assert "Your private knowledge vault" in text(at)
    assert any(b.label == "Add the sample projects" for b in at.button)


@pytest.mark.parametrize("view", ["Ask", "Documents", "Dates", "Settings"])
def test_every_view_renders_for_a_sample_project(app_env, view):
    vault_module.Vault().add_sample_projects()
    at = run(view)
    assert not at.exception
    assert at.title[0].value == "Home (sample)"


def test_asking_without_a_model_shows_the_best_passages(app_env):
    vault_module.Vault().add_sample_projects()
    at = run("Ask")
    at.chat_input[0].set_value("How much is the monthly rent?").run()
    assert not at.exception
    assert "Best-matching passages" in text(at)


def test_demo_mode_hides_folders_and_server_addresses(app_env, monkeypatch):
    monkeypatch.setenv("KV_DEMO_MODE", "1")
    at = run("Settings")
    assert not at.exception
    assert not [t for t in at.text_input if t.label == "Server address"]
    assert not [t for t in at.toggle if "server address" in t.label]
    at = run("Documents")
    assert "online demo" in text(at)
    assert not [t for t in at.text_input if t.label == "Folder"]


def test_answers_to_a_papers_questions_render_with_their_working(app_env):
    vault = vault_module.Vault()
    project = vault.create_project("Exam prep")
    chat = project.new_chat("Answer all the questions")
    project.add_message(chat, "user", {"content": "Answer all the questions"})
    results = [
        {"number": 1, "choice": "C", "option": "36", "lettered": True, "working": "12 x 3 = 36\nAnswer: (C)",
         "where": "page 2"},
        {"number": 2, "choice": None, "option": "", "lettered": True, "working": "B or C", "where": "page 2"},
        {"number": 3, "picture": True, "where": "page 3"},
    ]
    project.add_message(chat, "assistant", {"content": "1. (C) 36", "model": "fake", "paper": {
        "filename": "test.pdf", "total": 3, "results": results, "missing": [], "others": [], "stopped": False,
        "error": ""}})
    at = run("Ask", project_id=project.id, chat_id=chat)
    assert not at.exception
    labels = [e.label for e in at.expander]
    assert "**1. (C) 36**" in labels and any("not sure" in label for label in labels)
    assert "1 of 3 questions answered" in text(at) and "Not answered: 3" in text(at)
