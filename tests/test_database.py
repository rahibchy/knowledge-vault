import sqlite3
from datetime import datetime

import database
from models import Document


def test_database_creation(vault):
    connection = sqlite3.connect(database.DATABASE_NAME)
    result = connection.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='documents'"
    ).fetchone()
    connection.close()

    assert result is not None


def test_document_exists_matches_on_content_not_path(vault):
    assert not database.document_exists("abc123")
    database.save_document(Document(None, "handbook.txt", "/docs/handbook.txt", "text", datetime.now(), "abc123"))
    assert database.document_exists("abc123")


def test_old_database_is_upgraded(tmp_path, monkeypatch):
    db = tmp_path / "old.db"
    connection = sqlite3.connect(db)
    connection.execute(
        "CREATE TABLE documents (id INTEGER PRIMARY KEY AUTOINCREMENT, filename TEXT NOT NULL, "
        "filepath TEXT NOT NULL, content TEXT NOT NULL, created_at TEXT NOT NULL)"
    )
    connection.commit()
    connection.close()
    monkeypatch.setattr(database, "DATABASE_NAME", db)

    database.create_database()

    database.save_document(Document(None, "a.txt", "/a.txt", "text", datetime.now(), "hash1"))
    assert database.document_exists("hash1")
