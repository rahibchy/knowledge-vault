import pytest

from test_vault import EXPENSES, LEAVE


def test_same_question_in_another_project_never_returns_these_passages(vault):
    a, b = vault.create_project("A"), vault.create_project("B")
    a.add_bytes("leave.txt", LEAVE)
    b.add_bytes("expenses.txt", EXPENSES)

    assert [p.source for p in a.retrieve("annual leave days per year")] == ["leave.txt"]
    assert b.retrieve("annual leave days per year") == []
    assert [p.source for p in b.retrieve("expense claims travel")] == ["expenses.txt"]
    assert a.retrieve("expense claims travel") == []


def test_asking_in_an_empty_project_does_not_call_the_model(vault, llm):
    vault.create_project("A").add_bytes("leave.txt", LEAVE)
    other = vault.create_project("B")
    assert other.ask("annual leave days per year").retrieved == []
    assert llm.prompts == []


def test_chats_of_one_project_cannot_be_read_through_another(vault):
    a, b = vault.create_project("A"), vault.create_project("B")
    chat = a.new_chat("Leave")
    a.add_message(chat, "user", {"text": "hello"})

    assert a.messages(chat)
    with pytest.raises(KeyError):
        b.messages(chat)
    with pytest.raises(KeyError):
        b.add_message(chat, "user", {"text": "intruder"})
    assert b.chats() == []


def test_deleting_a_project_removes_its_documents_and_chats_but_not_the_files(vault, tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "leave.txt").write_bytes(LEAVE)
    keep = vault.create_project("Keep")
    keep.add_bytes("expenses.txt", EXPENSES)
    doomed = vault.create_project("Doomed")
    doomed.add_folder(folder)
    doomed.sync()
    doomed.new_chat("Leave")
    assert doomed.documents()

    vault.delete_project(doomed)

    assert [p.name for p in vault.projects()] == ["Keep"]
    assert (folder / "leave.txt").read_bytes() == LEAVE
    assert vault.db.documents(doomed.id) == [] and vault.db.chats(doomed.id) == []
    assert len(keep.documents()) == 1
    assert [p.source for p in keep.retrieve("expense claims travel")] == ["expenses.txt"]


def test_the_same_file_can_be_in_two_projects_but_only_once_in_each(vault):
    a, b = vault.create_project("A"), vault.create_project("B")
    assert a.add_bytes("leave.txt", LEAVE).status == "added"
    assert b.add_bytes("leave.txt", LEAVE).status == "added"
    assert a.add_bytes("again.txt", LEAVE).status == "duplicate"
    assert len(a.documents()) == len(b.documents()) == 1

    a.remove(a.documents()[0].id)
    assert [p.source for p in b.retrieve("annual leave days per year")] == ["leave.txt"]


def test_project_names_are_unique_and_found_by_prefix(vault):
    vault.create_project("Home (sample)")
    with pytest.raises(ValueError):
        vault.create_project("home (SAMPLE)")
    with pytest.raises(ValueError):
        vault.create_project("   ")
    assert vault.project("home").name == "Home (sample)"
    with pytest.raises(KeyError):
        vault.project("work")
