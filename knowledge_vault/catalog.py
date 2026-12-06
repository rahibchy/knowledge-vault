"""SQLite record of what is in the vault: one row per document."""

import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


@dataclass
class DocumentRecord:
    id: str
    filename: str
    file_type: str
    size_bytes: int
    chunks: int
    content_hash: str
    added_at: str
    content: str = ""


class Catalog:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    chunks INTEGER NOT NULL,
                    content_hash TEXT NOT NULL UNIQUE,
                    added_at TEXT NOT NULL,
                    content TEXT NOT NULL
                )
                """
            )

    @contextmanager
    def _connect(self):
        connection = sqlite3.connect(self.path)
        try:
            with connection:  # commits on success, rolls back on error
                yield connection
        finally:
            connection.close()

    def add(self, record: DocumentRecord) -> None:
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (record.id, record.filename, record.file_type, record.size_bytes, record.chunks,
                 record.content_hash, record.added_at or datetime.now().isoformat(timespec="seconds"),
                 record.content),
            )

    def has_hash(self, content_hash: str) -> str | None:
        """Filename already stored with this exact content, if any."""
        with self._connect() as connection:
            row = connection.execute(
                "SELECT filename FROM documents WHERE content_hash = ?", (content_hash,)
            ).fetchone()
        return row[0] if row else None

    def remove(self, document_id: str) -> None:
        with self._connect() as connection:
            connection.execute("DELETE FROM documents WHERE id = ?", (document_id,))

    def all(self) -> list[DocumentRecord]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT id, filename, file_type, size_bytes, chunks, content_hash, added_at "
                "FROM documents ORDER BY added_at, filename"
            ).fetchall()
        return [DocumentRecord(*row) for row in rows]
