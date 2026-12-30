"""Things that once went wrong quietly: the wrong source named, a document lost, a private file read, or
something leaving the computer."""

import io
import itertools
import os
from pathlib import Path

import streamlit as st
from chromadb.errors import InternalError
from streamlit.testing.v1 import AppTest

import knowledge_vault.vault as vault_module
from knowledge_vault import crawler, facts, loaders, rag
from knowledge_vault.__main__ import main
from knowledge_vault.llm import Status
from test_app import APP, app_env, run  # noqa: F401  (app_env is a fixture)

OLD_RENT = "The monthly rent is 1200 dollars, payable on the first day."
NEW_RENT = "The monthly rent is 1350 dollars, payable on the first day."
_clock = itertools.count(1_000_000)


def write(path, text=OLD_RENT):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    stamp = next(_clock)  # every write is a new time, or a same-size edit would look unchanged
    os.utime(path, (stamp, stamp))
    return path


def shown(project):
    return sorted((d.filename, project.document_text(d)[0]) for d in project.documents())


# --- one content under two names ------------------------------------------------------------------

def test_editing_a_file_leaves_its_copy_under_the_copys_own_name(project, tmp_path):
    docs = tmp_path / "docs"
    write(docs / "contract.txt")
    write(docs / "contract - old.txt")
    project.add_folder(docs)
    project.sync()
    first = project.documents()[0].filename
    other = "contract.txt" if first == "contract - old.txt" else "contract - old.txt"

    write(docs / first, NEW_RENT)
    project.sync()

    assert shown(project) == sorted([(first, NEW_RENT), (other, OLD_RENT)])
    assert project.sync().summary() == "0 added, 0 updated, 0 removed, 2 unchanged"


def test_folder_copies_never_take_an_upload_or_an_added_file_with_them(project, tmp_path):
    project.add_bytes("lease.txt", OLD_RENT.encode())
    project.add_file(write(tmp_path / "elsewhere" / "letter.txt", NEW_RENT))
    docs = tmp_path / "docs"
    write(docs / "a.txt")
    write(docs / "b.txt", NEW_RENT)
    project.add_folder(docs)
    project.sync()

    (docs / "a.txt").unlink()
    project.sync()
    project.remove_folder(str(docs.resolve()))

    assert [d.filename for d in project.documents()] == ["lease.txt", "letter.txt"]


def test_removing_a_folder_keeps_the_copy_in_another_folder(project, tmp_path):
    for folder, name in (("one", "a.txt"), ("two", "b.txt")):
        write(tmp_path / folder / name)
        project.add_folder(tmp_path / folder)
        project.sync()

    assert project.remove_folder(str((tmp_path / "one").resolve())) == 0

    assert shown(project) == [("b.txt", OLD_RENT)]


def test_an_index_that_already_names_the_wrong_file_is_repaired(project, tmp_path, vault):
    docs = tmp_path / "docs"
    write(docs / "contract.txt")
    write(docs / "old.txt")
    project.add_folder(docs)
    project.sync()
    # What earlier versions left behind: contract.txt edited, the old text still filed under its name.
    path = write(docs / "contract.txt", NEW_RENT)
    result = project.add_bytes("new.txt", path.read_bytes())
    stale = vault.db.files(project.id)[str(path.resolve())]
    vault.db.put_file(project.id, type(stale)(str(path.resolve()), path.stat().st_mtime, path.stat().st_size,
                                              "x", next(d.id for d in vault.db.documents(project.id)
                                                        if d.filename == "new.txt"), "indexed", result.message))

    project.sync()

    assert ("old.txt", OLD_RENT) in shown(project)


def test_an_old_index_naming_a_deleted_file_is_repaired(project, tmp_path, vault):
    docs = tmp_path / "docs"
    write(docs / "a.txt")
    write(docs / "b.txt")
    project.add_folder(docs)
    project.sync()
    original = Path(vault.db.documents(project.id)[0].path)
    original.unlink()
    vault.db.remove_file(project.id, str(original))  # earlier versions forgot the file but kept its name

    project.sync()

    assert [d.filename for d in project.documents()] == [({"a.txt", "b.txt"} - {original.name}).pop()]


def test_editing_an_added_file_to_match_another_drops_the_old_version(project, tmp_path):
    project.add_bytes("new.txt", NEW_RENT.encode())
    path = write(tmp_path / "lease.txt")
    project.add_file(path)

    project.add_file(write(path, NEW_RENT))

    assert shown(project) == [("new.txt", NEW_RENT)]


# --- same name, same moment -----------------------------------------------------------------------

def test_files_that_share_a_name_are_cited_with_their_folder(project, tmp_path):
    write(tmp_path / "docs" / "2025" / "lease.txt")
    write(tmp_path / "docs" / "2026" / "lease.txt", NEW_RENT)
    project.add_folder(tmp_path / "docs")
    project.sync()

    assert {p.source for p in project.retrieve("What is the monthly rent?")} == {"2025/lease.txt", "2026/lease.txt"}
    assert sorted(d.filename for d in project.documents()) == ["2025/lease.txt", "2026/lease.txt"]


def test_adding_an_edited_file_again_replaces_it(project, tmp_path):
    path = write(tmp_path / "lease.txt")
    project.add_file(path)
    project.add_file(write(path, NEW_RENT))

    assert shown(project) == [("lease.txt", NEW_RENT)]


def test_importing_one_file_twice_at_once_keeps_it_searchable(project, vault, monkeypatch):
    real = vault.db.document_by_hash
    calls = []

    def late(project_id, content_hash):
        calls.append(1)
        return None if len(calls) == 1 else real(project_id, content_hash)

    project.add_bytes("lease.txt", OLD_RENT.encode())
    monkeypatch.setattr(vault.db, "document_by_hash", late)  # the second import checked before the first finished

    assert project.add_bytes("lease.txt", OLD_RENT.encode()).status == "duplicate"
    assert project.index.count() == 1


# --- what a folder scan holds back ----------------------------------------------------------------

def test_personal_and_secret_names_with_underscores_are_held_back(tmp_path):
    personal = ["my_id_card.txt", "w2_2025.txt", "P60_2025.txt", "john_ssn.txt"]
    secret = ["aws-credentials.txt", "credentials_prod.csv", "my secrets.txt"]
    ordinary = ["secretary-minutes.txt", "paid_cards.txt", "lesson.txt"]
    for name in personal + secret + ordinary:
        write(tmp_path / name)

    report = crawler.scan(tmp_path)

    assert sorted(f.path.name for f in report.files) == sorted(ordinary)
    assert sorted(f.path.name for f in report.sensitive) == sorted(personal)


# --- citations and dates --------------------------------------------------------------------------

def test_a_number_written_as_a_word_keeps_its_citation():
    passages = [rag.Passage(1, "Either side may end the lease with thirty days written notice.", "lease.txt", "", 0.8),
                rag.Passage(2, "Refunds are given within 30 days.", "shop.txt", "", 0.5)]

    assert rag.finish("The notice is 30 days [1].", "How much notice?", passages) == "The notice is 30 days [1]."
    assert rag.unsupported_figures("It is 24 months.", "", [rag.Passage(1, "for twenty-four months", "a", "", 1)]) == []


def test_slash_dates_are_found_only_when_the_order_is_certain():
    text = "Due 14/01/2027. Sent 01.25.2027. Unclear: 03/04/2027. Version 14/01.2027."

    assert sorted(str(d) for d, _ in facts.find_dates(text)) == ["2027-01-14", "2027-01-25"]


# --- readers --------------------------------------------------------------------------------------

def texts(name, data):
    return [s.text for s in loaders.load(name, data)]


def test_csv_with_a_title_above_the_headings_keeps_every_column():
    data = b"Account statement\nAccount,12345\nDate,Payee,Amount\n2026-03-01,Landlord,1200\n2026-03-02,Shop,15,late\n"

    assert texts("bank.csv", data) == ["Account statement", "Account | 12345",
                                       "Date: 2026-03-01; Payee: Landlord; Amount: 1200",
                                       "Date: 2026-03-02; Payee: Shop; Amount: 15; late"]
    assert texts("plans.csv", b"Name,Plan,\nSlack,All,new\nOkta,Big,old\n") == ["Name: Slack; Plan: All; new",
                                                                             "Name: Okta; Plan: Big; old"]


def test_html_text_in_plain_divs_is_read_once():
    data = b"<body><div>Invoice <div><b>Total due:</b> $450</div><p>Thanks</p></div></body>"

    assert texts("x.html", data) == ["Invoice\nTotal due: $450\nThanks"]


def test_grouped_slide_shapes_and_utf16_text_are_read():
    from pptx import Presentation

    deck = Presentation()
    group = deck.slides.add_slide(deck.slide_layouts[6]).shapes.add_group_shape()
    group.shapes.add_group_shape().shapes.add_textbox(0, 0, 100, 100).text_frame.text = "Grouped words"
    buffer = io.BytesIO()
    deck.save(buffer)

    assert texts("x.pptx", buffer.getvalue()) == ["Grouped words"]
    assert texts("x.txt", "Rent is 1200".encode("utf-16")) == ["Rent is 1200"]


# --- command line ---------------------------------------------------------------------------------

def test_folder_remove_takes_a_relative_path_and_says_when_nothing_matches(app_env, monkeypatch, capsys):
    write(app_env / "docs" / "a.txt")
    vault = vault_module.Vault()
    project = vault.create_project("P")
    project.add_folder(app_env / "docs")
    project.sync()
    monkeypatch.chdir(app_env)

    assert main(["folder", "remove", "nothing"]) == 1
    assert main(["folder", "remove", "docs"]) == 0
    assert "1 documents" in capsys.readouterr().out and project.folders() == []


# --- the web app ----------------------------------------------------------------------------------

def test_images_in_documents_and_answers_are_never_drawn(app_env):
    vault = vault_module.Vault()
    project = vault.create_project("P")
    chat = project.new_chat("![t](http://x.test/title.png)")
    bad = "Rent.\n\n![logo](http://x.test/a.png)"
    passage = rag.Passage(1, bad, "a.txt", "", 0.9).to_dict()
    project.add_message(chat, "user", {"content": bad})
    project.add_message(chat, "assistant", {"content": bad + " [1]", "cited": [passage], "retrieved": [passage]})

    at = run("Ask", project_id=project.id, chat_id=chat)

    assert not at.exception
    drawn = [m.value for m in at.markdown] + [b.label for b in at.button]
    assert drawn and not [t for t in drawn if "![" in t]


def test_a_second_window_does_not_undo_settings(app_env, monkeypatch):
    monkeypatch.setenv("KV_LLM_PROVIDER", "custom")
    monkeypatch.setenv("KV_LLM_MODEL", "m1")
    vault = vault_module.Vault()
    project = vault.create_project("Two")
    project.add_bytes("a.txt", b"The rent is due.")
    saved = lambda: vault.project(project.id).settings  # noqa: E731
    toggle = f"web-toggle-{project.id}"
    provider = f"provider-{project.id}"

    def window():
        st.cache_resource.clear()
        at = AppTest.from_file(APP, default_timeout=60)
        at.session_state["view"] = "Settings"
        return at.run()

    vault.project(project.id).update_settings(model={"provider": "openai", "model": "gpt-4.1-mini", "base_url": ""})
    a, b = window(), window()
    a.selectbox(key=provider).set_value("ollama").run()
    b.run()
    assert saved()["model"]["provider"] == "ollama"

    b = window()
    a.selectbox(key=provider).set_value("lmstudio").run()
    b.toggle(key=toggle).set_value(True).run()  # b's page was drawn before a's change
    assert saved() == {"allow_web": True, "model": {"provider": "lmstudio", "model": "", "base_url": ""}}

    a.run()
    a.toggle(key=toggle).set_value(False).run()
    b.run()
    assert saved()["allow_web"] is False

    b.text_input(key=f"rename-{project.id}")  # b still shows the old name
    a.text_input(key=f"rename-{project.id}").set_value("Renamed").run()
    b.run()
    assert vault.project(project.id).name == "Renamed"


def test_the_open_chat_can_be_deleted_and_older_chats_opened(app_env):
    vault = vault_module.Vault()
    project = vault.create_project("P")
    chats = [project.new_chat(f"chat {i}") for i in range(32)]

    at = run("Ask", project_id=project.id, chat_id=chats[0])
    assert not at.exception and at.button(key=f"chat-{chats[0]}")
    at.button(key=f"del-chat-{chats[0]}").click().run()

    assert not at.exception
    assert [c.id for c in project.chats()] == sorted(chats[1:], reverse=True)


def test_a_hosted_model_is_not_called_offline(app_env, monkeypatch):
    monkeypatch.setenv("KV_LLM_PROVIDER", "custom")
    monkeypatch.setenv("KV_LLM_BASE_URL", "https://models.example.test/v1")
    monkeypatch.setenv("KV_LLM_MODEL", "m1")
    vault_module.Vault().create_project("P")

    at = run()

    assert not at.exception
    assert any("hosted model" in c.value for c in at.caption) and not any("offline" in c.value for c in at.caption)


def test_search_reads_the_index_again_after_another_process_changed_it(project, vault, monkeypatch):
    project.add_bytes("lease.txt", OLD_RENT.encode())
    fresh = project.index

    class Stale:
        def count(self):
            raise InternalError("Error finding id")

    project.index = Stale()
    monkeypatch.setattr(vault.vectors, "reopen", lambda project_id: fresh)

    assert [p.source for p in project.retrieve("What is the monthly rent?")] == ["lease.txt"]


def test_a_choice_survives_a_click_while_the_model_list_loads(app_env, monkeypatch):
    from knowledge_vault.llm import LLM

    project = vault_module.Vault().create_project("P")
    project.update_settings(model={"provider": "openai", "model": "gpt-4.1-mini", "base_url": ""})
    at = run("Settings")
    calls = []

    def interrupted(self):
        calls.append(1)
        if len(calls) == 1:
            st.rerun()  # what another click does while this call waits
        return []

    monkeypatch.setattr(LLM, "list_models", interrupted)
    at.selectbox(key=f"provider-{project.id}").set_value("lmstudio").run()

    assert calls and vault_module.Vault().project(project.id).settings["model"]["provider"] == "lmstudio"


def test_the_evaluation_never_sends_one_providers_key_to_another(monkeypatch):
    import importlib.util

    path = Path(__file__).resolve().parent.parent / "scripts" / "evaluate.py"
    spec = importlib.util.spec_from_file_location("evaluate_script", path)
    evaluate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluate)
    seen = []

    class Model:
        def __init__(self, config):
            seen.append(config)

        def status(self):
            return Status(False, "stop here")

    monkeypatch.setenv("KV_LLM_PROVIDER", "openai")
    monkeypatch.setenv("KV_LLM_API_KEY", "openai-secret")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr(evaluate, "LLM", Model)
    monkeypatch.setattr("sys.argv", ["evaluate.py", "--provider", "groq"])

    assert evaluate.main() == 1 and seen[0].provider == "groq" and seen[0].api_key == ""
