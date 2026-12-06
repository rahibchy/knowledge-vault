import pytest

import database
import document_service
import vector_store


def write(path, text):
    path.write_text(text, encoding="utf-8")
    return path


def chunk_count():
    return vector_store.create_vector_store()._collection.count()


def test_same_content_under_another_path_is_skipped(vault):
    first = write(vault / "handbook.txt", "Annual leave is 20 days.")
    (vault / "copy").mkdir()
    second = write(vault / "copy" / "handbook-copy.txt", "Annual leave is 20 days.")

    assert document_service.import_document(str(first))
    assert not document_service.import_document(str(second))
    assert len(database.get_all_documents()) == 1


def test_failed_indexing_records_nothing_and_can_be_retried(vault, monkeypatch):
    doc = write(vault / "handbook.txt", "Annual leave is 20 days.")
    real_add = document_service.add_document_to_vector_store

    def broken(*args, **kwargs):
        raise RuntimeError("embedding model unavailable")

    monkeypatch.setattr(document_service, "add_document_to_vector_store", broken)
    assert not document_service.import_document(str(doc))
    assert database.get_all_documents() == []

    monkeypatch.setattr(document_service, "add_document_to_vector_store", real_add)
    assert document_service.import_document(str(doc))
    assert len(database.get_all_documents()) == 1


def test_database_failure_removes_the_indexed_chunks(vault, monkeypatch):
    doc = write(vault / "handbook.txt", "Annual leave is 20 days.")

    def broken(document):
        raise RuntimeError("disk full")

    monkeypatch.setattr(document_service, "save_document", broken)

    assert not document_service.import_document(str(doc))
    assert chunk_count() == 0
