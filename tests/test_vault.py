import pytest

from knowledge_vault import rag
from conftest import FakeLLM

LEAVE = b"Annual leave policy: staff receive twenty days of annual leave per year."
EXPENSES = b"Expense claims for client travel must be submitted within thirty days."


def test_same_content_under_another_name_is_a_duplicate(vault):
    assert vault.add_bytes("leave.txt", LEAVE).status == "added"
    result = vault.add_bytes("leave-copy.txt", LEAVE)
    assert result.status == "duplicate" and "leave.txt" in result.message
    assert len(vault.documents()) == 1


def test_failed_indexing_records_nothing_and_can_be_retried(vault, monkeypatch):
    real_add = vault.store.add

    def broken(chunks):
        raise RuntimeError("embedding model unavailable")

    monkeypatch.setattr(vault.store, "add", broken)
    assert vault.add_bytes("leave.txt", LEAVE).status == "error"
    assert vault.documents() == []

    monkeypatch.setattr(vault.store, "add", real_add)
    assert vault.add_bytes("leave.txt", LEAVE).status == "added"


def test_catalog_failure_removes_the_indexed_chunks(vault, monkeypatch):
    def broken(record):
        raise RuntimeError("disk full")

    monkeypatch.setattr(vault.catalog, "add", broken)
    assert vault.add_bytes("leave.txt", LEAVE).status == "error"
    assert vault.store.count() == 0


def test_remove_clears_catalog_and_vectors(vault):
    vault.add_bytes("leave.txt", LEAVE)
    vault.add_bytes("expenses.txt", EXPENSES)
    leave = next(d for d in vault.documents() if d.filename == "leave.txt")

    vault.remove(leave.id)

    assert [d.filename for d in vault.documents()] == ["expenses.txt"]
    assert vault.store.count() == 1


def test_empty_and_unsupported_files_are_reported(vault):
    assert "No text" in vault.add_bytes("blank.txt", b"   \n").message
    assert vault.add_bytes("photo.png", b"\x89PNG").status == "error"
    assert vault.documents() == []


def test_add_file_resolves_paths(vault, tmp_path):
    path = tmp_path / "leave.txt"
    path.write_bytes(LEAVE)
    assert vault.add_file(f'"{path}"').status == "added"   # pasted Windows paths come with quotes
    assert vault.add_file(tmp_path / "missing.txt").status == "error"


def test_samples_load(vault):
    results = vault.add_samples()
    assert {r.status for r in results} == {"added"}
    assert len(results) == 8


# --- answering -----------------------------------------------------------------------------------

@pytest.fixture
def stocked(vault):
    vault.add_bytes("leave.txt", LEAVE)
    vault.add_bytes("expenses.txt", EXPENSES)
    return vault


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
