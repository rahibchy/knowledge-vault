import sqlite3

import database


def test_database_creation(tmp_path, monkeypatch):
    db = tmp_path / "vault.db"
    monkeypatch.setattr(database, "DATABASE_NAME", db)

    database.create_database()

    connection = sqlite3.connect(db)
    result = connection.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='documents'"
    ).fetchone()
    connection.close()

    assert result is not None


def test_document_exists_detects_reimport(tmp_path, monkeypatch):
    from datetime import datetime

    from models import Document

    monkeypatch.setattr(database, "DATABASE_NAME", tmp_path / "vault.db")
    database.create_database()

    assert not database.document_exists("docs/handbook.txt")
    database.save_document(Document(None, "handbook.txt", "docs/handbook.txt", "text", datetime.now()))
    assert database.document_exists("docs/handbook.txt")
