import os
import shutil
from dataclasses import replace

import pytest

from knowledge_vault import crawler
from knowledge_vault.vault import SAMPLE_PROJECTS, Vault
from conftest import FakeEmbedder, FakeLLM

LEAVE = "Annual leave policy: staff receive twenty days of annual leave per year."
EXPENSES = "Expense claims for client travel must be submitted within thirty days."


def write(path, text=LEAVE):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def names(files):
    return sorted(f.path.name for f in files)


@pytest.fixture
def docs(tmp_path):
    return tmp_path / "docs"


# --- what a folder scan includes ------------------------------------------------------------------

def test_preview_lists_documents_and_reads_nothing(project, docs):
    write(docs / "leave.txt")
    write(docs / "nested" / "expenses.txt", EXPENSES)

    report = project.preview(docs)

    assert names(report.files) == ["expenses.txt", "leave.txt"]
    assert report.sensitive == []
    assert project.documents() == [] and project.folders() == []


def test_preview_skips_program_hidden_and_secret_folders_and_files(project, docs):
    write(docs / "leave.txt")
    for skipped in (".git", "node_modules", ".hidden", "__pycache__"):
        write(docs / skipped / "inside.txt", EXPENSES)
    write(docs / ".env", "API_KEY=abc")
    write(docs / ".hidden-note.txt")
    write(docs / "id_rsa", "-----BEGIN PRIVATE KEY-----")
    write(docs / "server.pem", "-----BEGIN CERTIFICATE-----")
    write(docs / "passwords.txt")
    (docs / "photo.png").write_bytes(b"\x89PNG")

    report = project.preview(docs)

    assert names(report.files) == ["leave.txt"] and report.sensitive == []
    assert report.skipped["other file types"] == 1
    assert report.skipped["files that may hold passwords or keys"] >= 4


def test_files_over_the_size_limit_are_skipped(project, docs, monkeypatch):
    monkeypatch.setattr(crawler, "MAX_FILE_BYTES", 100)
    write(docs / "small.txt", "short note about leave")
    write(docs / "big.txt", LEAVE * 10)

    report = project.preview(docs)

    assert names(report.files) == ["small.txt"]
    assert report.skipped["larger than 50 MB"] == 1


def test_personal_looking_names_are_listed_apart_and_not_indexed_unless_approved(project, docs):
    write(docs / "leave.txt")
    write(docs / "passport-details.txt", "Passport number 123456789, expires 2031.")

    report = project.preview(docs)
    assert names(report.files) == ["leave.txt"]
    assert names(report.sensitive) == ["passport-details.txt"]

    project.add_folder(docs)
    project.sync()
    assert [d.filename for d in project.documents()] == ["leave.txt"]

    project.add_folder(docs, approved=["passport-details.txt"])
    project.sync()
    assert sorted(d.filename for d in project.documents()) == ["leave.txt", "passport-details.txt"]


def test_approve_all_indexes_every_personal_looking_file(project, docs):
    write(docs / "passport-details.txt", "Passport number 123456789.")
    project.add_folder(docs, approve_all=True)
    project.sync()
    assert [d.filename for d in project.documents()] == ["passport-details.txt"]


def test_secret_files_are_never_indexed_even_when_everything_is_approved(project, docs):
    write(docs / ".env", "API_KEY=abc")
    write(docs / "leave.txt")
    project.add_folder(docs, approve_all=True)
    project.sync()
    assert [d.filename for d in project.documents()] == ["leave.txt"]


def test_excluded_subfolders_are_skipped(project, docs):
    write(docs / "leave.txt")
    write(docs / "archive" / "old.txt", EXPENSES)
    project.add_folder(docs, excluded=["archive"])
    project.sync()
    assert [d.filename for d in project.documents()] == ["leave.txt"]


def test_a_removed_document_stays_out_until_the_folder_is_added_again(project, docs):
    write(docs / "leave.txt")
    write(docs / "copy" / "leave.txt")   # the same content twice is one document
    write(docs / "expenses.txt", EXPENSES)
    project.add_folder(docs)
    project.sync()

    project.remove(next(d for d in project.documents() if "leave" in d.filename).id)
    project.sync()
    project.sync()
    assert [d.filename for d in project.documents()] == ["expenses.txt"]

    project.add_folder(docs)
    project.sync()
    assert len(project.documents()) == 2


# --- sync -----------------------------------------------------------------------------------------

def test_sync_indexes_new_files_and_reports_unchanged_ones(project, docs):
    write(docs / "leave.txt")
    project.add_folder(docs)

    first = project.sync()
    assert first.added == ["leave.txt"] and first.unchanged == 0

    write(docs / "expenses.txt", EXPENSES)
    second = project.sync()
    assert second.added == ["expenses.txt"] and second.unchanged == 1
    assert second.updated == [] and second.removed == []
    assert len(project.documents()) == 2


def test_sync_reindexes_a_changed_file_and_forgets_the_old_text(project, docs):
    path = write(docs / "leave.txt")
    project.add_folder(docs)
    project.sync()

    path.write_text("Annual leave policy: staff now receive twenty five days of leave.", encoding="utf-8")
    stat = path.stat()
    os.utime(path, (stat.st_atime, stat.st_mtime + 60))
    report = project.sync()

    assert report.updated == ["leave.txt"] and report.added == []
    assert len(project.documents()) == 1
    texts = " ".join(p.text for p in project.retrieve("annual leave days"))
    assert "twenty five" in texts and "twenty days" not in texts


def test_a_touched_file_with_the_same_content_is_not_indexed_again(project, docs):
    path = write(docs / "leave.txt")
    project.add_folder(docs)
    project.sync()

    stat = path.stat()
    os.utime(path, (stat.st_atime, stat.st_mtime + 60))
    report = project.sync()

    assert report.unchanged == 1 and report.added == [] and report.updated == []


def test_sync_removes_documents_of_deleted_files(project, docs):
    write(docs / "leave.txt")
    gone = write(docs / "expenses.txt", EXPENSES)
    project.add_folder(docs)
    project.sync()

    gone.unlink()
    report = project.sync()

    assert report.removed == ["expenses.txt"]
    assert [d.filename for d in project.documents()] == ["leave.txt"]
    assert project.index.count() == 1


def test_sync_keeps_uploaded_documents(project, docs):
    write(docs / "leave.txt")
    project.add_bytes("uploaded.txt", EXPENSES.encode())
    project.add_folder(docs)
    project.sync()
    assert sorted(d.filename for d in project.documents()) == ["leave.txt", "uploaded.txt"]


def test_sync_reports_files_it_cannot_read_and_retries_them(project, docs):
    write(docs / "leave.txt")
    (docs / "broken.docx").write_bytes(b"not a real docx")
    project.add_folder(docs)

    report = project.sync()
    assert [name for name, _ in report.errors] == ["broken.docx"]
    assert [d.filename for d in project.documents()] == ["leave.txt"]
    assert "could not be read" in report.summary()

    assert [name for name, _ in project.sync().errors] == ["broken.docx"]  # tried again, not silently skipped


def test_remove_folder_removes_the_documents_it_added(project, docs):
    write(docs / "leave.txt")
    project.add_bytes("uploaded.txt", EXPENSES.encode())
    project.add_folder(docs)
    project.sync()

    removed = project.remove_folder(str(docs.resolve()))

    assert removed == 1
    assert [d.filename for d in project.documents()] == ["uploaded.txt"]
    assert project.folders() == [] and project.index.count() == 1
    assert (docs / "leave.txt").exists()


def test_a_folder_that_disappears_does_not_wipe_the_project(project, docs):
    write(docs / "leave.txt")
    project.add_folder(docs)
    project.sync()

    shutil.rmtree(docs)
    report = project.sync()

    assert report.removed == []
    assert [d.filename for d in project.documents()] == ["leave.txt"]


def test_adding_a_missing_folder_is_an_error(project, tmp_path):
    with pytest.raises(ValueError, match="Folder not found"):
        project.preview(tmp_path / "nowhere")


# --- demo mode ------------------------------------------------------------------------------------

@pytest.fixture
def demo(settings):
    vault = Vault(replace(settings, demo_mode=True), embedder=FakeEmbedder(), llm=FakeLLM())
    return vault.create_project("Demo")


def test_demo_mode_refuses_arbitrary_folders(demo, docs):
    write(docs / "leave.txt")
    with pytest.raises(PermissionError):
        demo.preview(docs)
    with pytest.raises(PermissionError):
        demo.add_folder(docs)
    assert demo.folders() == []


def test_demo_mode_still_loads_the_sample_folders(demo):
    demo.add_folder(SAMPLE_PROJECTS["Home (sample)"], approve_all=True)
    assert len(demo.folders()) == 1


def test_demo_mode_turns_web_lookup_off_even_when_the_setting_is_on(demo):
    demo.update_settings(allow_web=True)
    assert demo.settings["allow_web"] is True and demo.allow_web is False
    with pytest.raises(PermissionError):
        demo.web_passages("leave", "how many days of leave")
