import sqlite3
from pathlib import Path

from models import Document

# Stored next to the project, not wherever the app happens to be launched from.
DATABASE_NAME = Path(__file__).resolve().parent.parent / "knowledge_vault.db"


def connect() -> sqlite3.Connection:
    return sqlite3.connect(DATABASE_NAME)


def create_database() -> None:
    connection = connect()

    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS documents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL,
            filepath TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TEXT NOT NULL,
            content_hash TEXT
        )
        """
    )

    # Databases created by earlier versions lack the hash column.
    columns = {row[1] for row in connection.execute("PRAGMA table_info(documents)")}
    if "content_hash" not in columns:
        connection.execute("ALTER TABLE documents ADD COLUMN content_hash TEXT")

    connection.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_documents_hash ON documents(content_hash)"
    )

    connection.commit()
    connection.close()


def save_document(document: Document) -> None:
    connection = connect()

    connection.execute(
        """
        INSERT INTO documents
        (filename, filepath, content, created_at, content_hash)
        VALUES (?, ?, ?, ?, ?)
        """,
        (
            document.filename,
            document.filepath,
            document.content,
            document.created_at.isoformat(),
            document.content_hash,
        ),
    )

    connection.commit()
    connection.close()


def get_all_documents() -> list[tuple]:
    connection = connect()

    documents = connection.execute(
        """
        SELECT filename, filepath, created_at
        FROM documents
        ORDER BY created_at
        """
    ).fetchall()

    connection.close()

    return documents


def document_exists(content_hash: str) -> bool:
    """True if a file with exactly this content has already been imported, under any name or path."""
    connection = connect()

    found = connection.execute(
        "SELECT 1 FROM documents WHERE content_hash = ? LIMIT 1",
        (content_hash,),
    ).fetchone() is not None

    connection.close()

    return found
