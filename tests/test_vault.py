import pytest

from knowledge_vault import rag

LEAVE = b"Annual leave policy: staff receive twenty days of annual leave per year."
EXPENSES = b"Expense claims for client travel must be submitted within thirty days."


def test_same_content_under_another_name_is_a_duplicate(project):
    assert project.add_bytes("leave.txt", LEAVE).status == "added"
    result = project.add_bytes("leave-copy.txt", LEAVE)
    assert result.status == "duplicate" and "leave.txt" in result.message
    assert len(project.documents()) == 1


def test_failed_indexing_records_nothing_and_can_be_retried(project, monkeypatch):
    real_add = project.index.add

    def broken(chunks, vectors):
        raise RuntimeError("embedding model unavailable")

    monkeypatch.setattr(project.index, "add", broken)
    assert project.add_bytes("leave.txt", LEAVE).status == "error"
    assert project.documents() == []

    monkeypatch.setattr(project.index, "add", real_add)
    assert project.add_bytes("leave.txt", LEAVE).status == "added"


def test_catalog_failure_removes_the_indexed_chunks(project, vault, monkeypatch):
    def broken(*args):
        raise RuntimeError("disk full")

    monkeypatch.setattr(vault.db, "add_document", broken)
    assert project.add_bytes("leave.txt", LEAVE).status == "error"
    assert project.index.count() == 0


def test_remove_clears_catalog_and_vectors(project):
    project.add_bytes("leave.txt", LEAVE)
    project.add_bytes("expenses.txt", EXPENSES)
    leave = next(d for d in project.documents() if d.filename == "leave.txt")

    project.remove(leave.id)

    assert [d.filename for d in project.documents()] == ["expenses.txt"]
    assert project.index.count() == 1


def test_empty_and_unsupported_files_are_reported(project):
    assert "No text" in project.add_bytes("blank.txt", b"   \n").message
    assert project.add_bytes("photo.png", b"\x89PNG").status == "error"
    assert project.documents() == []


def test_add_file_resolves_paths(project, tmp_path):
    path = tmp_path / "leave.txt"
    path.write_bytes(LEAVE)
    assert project.add_file(f'"{path}"').status == "added"   # pasted Windows paths come with quotes
    assert project.add_file(tmp_path / "missing.txt").status == "error"


def test_sample_projects_load(vault):
    by_name = {p.name: p for p in vault.add_sample_projects()}
    assert len(by_name["Lumen Desk (sample)"].documents()) == 8
    assert len(by_name["Home (sample)"].documents()) == 7
    vault.add_sample_projects()
    assert len(vault.projects()) == 2   # running it again adds nothing


# --- answering -----------------------------------------------------------------------------------

@pytest.fixture
def stocked(project):
    project.add_bytes("leave.txt", LEAVE)
    project.add_bytes("expenses.txt", EXPENSES)
    return project


def test_off_topic_question_is_refused_without_calling_the_model(stocked, llm):
    answer = stocked.ask("Who won the football match yesterday?")
    assert answer.text == rag.NOT_FOUND
    assert answer.cited == [] and answer.retrieved == []
    assert llm.prompts == []


def test_only_cited_passages_are_sources(stocked):
    answer = stocked.ask("How many days of annual leave do staff receive per year?")
    assert [p.source for p in answer.cited] == ["leave.txt"]


def test_model_refusal_has_no_sources(stocked, llm):
    llm.reply = rag.NOT_FOUND
    answer = stocked.ask("How many days of annual leave per year?")
    assert answer.cited == []


def test_uncited_answer_keeps_context_but_claims_no_sources(stocked, llm):
    llm.reply = "Twenty days."
    answer = stocked.ask("How many days of annual leave per year?")
    assert answer.cited == [] and answer.retrieved


def test_prompt_numbers_passages_with_their_location(stocked, llm):
    stocked.ask("annual leave days per year")
    assert "[1] (leave.txt)" in llm.prompts[0]
    assert rag.NOT_FOUND in llm.prompts[0]


def test_stream_returns_passages_then_tokens(stocked):
    passages, tokens = stocked.ask_stream("annual leave days per year")
    assert passages[0].source == "leave.txt"
    assert "".join(tokens) == "Twenty days [1]."
    assert stocked.ask_stream("football results")[1] is None


@pytest.mark.parametrize("text, expected", [
    ("A [1] and B [3].", [1, 3]),
    ("Both [1, 2].", [1, 2]),
    ("No markers.", []),
    ("I couldn't find that in your documents [1].", []),
])
def test_citation_parsing(text, expected):
    passages = [rag.Passage(n, "t", "s", "", 0.9) for n in (1, 2, 3)]
    assert [p.number for p in rag.cited(text, passages)] == expected
