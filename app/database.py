import sqlite3

from models import Document

from pathlib import Path


DATABASE_NAME = Path("knowledge_vault.db")


def create_database() -> None:
    connection = sqlite3.connect(DATABASE_NAME)

    cursor = connection.cursor()

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS documents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL,
            filepath TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )

    connection.commit()
    connection.close()

def save_document(document: Document) -> None:
    connection = sqlite3.connect(DATABASE_NAME)

    cursor = connection.cursor()

    cursor.execute(
        """
        INSERT INTO documents
        (filename, filepath, content, created_at)
        VALUES (?, ?, ?, ?)
        """,
        (
            document.filename,
            document.filepath,
            document.content,
            document.created_at.isoformat(),
        ),
    )

    connection.commit()
    connection.close()

def get_all_documents() -> list[tuple]:
    connection = sqlite3.connect(DATABASE_NAME)

    cursor = connection.cursor()

    cursor.execute(
        """
        SELECT filename, filepath, created_at
        FROM documents
        """
    )

    documents = cursor.fetchall()

    connection.close()

    return documents


def document_exists(filepath: str) -> bool:
    """True if a document with this path has already been imported."""
    connection = sqlite3.connect(DATABASE_NAME)

    cursor = connection.cursor()

    cursor.execute(
        "SELECT 1 FROM documents WHERE filepath = ? LIMIT 1",
        (filepath,),
    )

    found = cursor.fetchone() is not None

    connection.close()

    return found