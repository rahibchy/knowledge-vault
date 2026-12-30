"""SQLite storage for everything except the vectors: projects, folders, files, documents, chats and facts.

One database file (data/library.db). Every row that belongs to a project carries its project_id, and every
query filters on it, so one project's documents and chats never show up in another. Deleting a project deletes
its rows; the user's own files are never touched.
"""

import json
import sqlite3
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS projects (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL,
    settings TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS folders (
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    path TEXT NOT NULL,
    excluded TEXT NOT NULL DEFAULT '[]',
    approved TEXT NOT NULL DEFAULT '[]',
    added_at TEXT NOT NULL,
    PRIMARY KEY (project_id, path)
);
CREATE TABLE IF NOT EXISTS documents (
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    id TEXT NOT NULL,
    filename TEXT NOT NULL,
    file_type TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    chunks INTEGER NOT NULL,
    content_hash TEXT NOT NULL,
    added_at TEXT NOT NULL,
    path TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (project_id, id),
    UNIQUE (project_id, content_hash)
);
CREATE TABLE IF NOT EXISTS files (
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    path TEXT NOT NULL,
    mtime REAL NOT NULL,
    size INTEGER NOT NULL,
    content_hash TEXT NOT NULL DEFAULT '',
    document_id TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL,
    message TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (project_id, path)
);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    text, project_id UNINDEXED, document_id UNINDEXED, chunk_id UNINDEXED, tokenize = 'porter unicode61'
);
CREATE TABLE IF NOT EXISTS facts (
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    document_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    value TEXT NOT NULL,
    sentence TEXT NOT NULL,
    source TEXT NOT NULL,
    location TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS facts_by_project ON facts (project_id, kind, value);
CREATE TABLE IF NOT EXISTS chats (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id INTEGER NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS embedding_cache (
    key TEXT PRIMARY KEY,
    vector TEXT NOT NULL
);
"""


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


@dataclass
class ProjectRecord:
    id: str
    name: str
    created_at: str
    settings: dict = field(default_factory=dict)


@dataclass
class FolderRecord:
    path: str
    excluded: list[str]   # sub-paths the user left out
    approved: list[str]   # personal-looking files the user chose to include
    added_at: str


@dataclass
class DocumentRecord:
    id: str
    filename: str
    file_type: str
    size_bytes: int
    chunks: int
    content_hash: str
    added_at: str
    path: str = ""   # where it was found on disk; empty for uploads


@dataclass
class FileRecord:
    path: str
    mtime: float
    size: int
    content_hash: str
    document_id: str
    status: str      # "indexed", "duplicate" or "error"
    message: str


@dataclass
class Fact:
    kind: str        # "date"
    value: str       # ISO date for dates
    sentence: str
    source: str
    location: str = ""
    document_id: str = ""


@dataclass
class ChatRecord:
    id: int
    title: str
    updated_at: str


class Database:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._lock = threading.RLock()  # the web app indexes in a background thread
        with self.connect() as db:
            db.executescript(SCHEMA)

    @contextmanager
    def connect(self):
        with self._lock:
            connection = sqlite3.connect(self.path, timeout=30)
            connection.execute("PRAGMA foreign_keys = ON")
            try:
                with connection:  # commits on success, rolls back on error
                    yield connection
            finally:
                connection.close()

    # --- projects --------------------------------------------------------------------------------

    def add_project(self, record: ProjectRecord) -> None:
        with self.connect() as db:
            db.execute("INSERT INTO projects VALUES (?, ?, ?, ?)",
                       (record.id, record.name, record.created_at, json.dumps(record.settings)))

    def projects(self) -> list[ProjectRecord]:
        with self.connect() as db:
            rows = db.execute("SELECT id, name, created_at, settings FROM projects ORDER BY created_at, name").fetchall()
        return [ProjectRecord(i, n, c, json.loads(s)) for i, n, c, s in rows]

    def update_project(self, project_id: str, name: str | None = None, settings: dict | None = None) -> None:
        with self.connect() as db:
            if name is not None:
                db.execute("UPDATE projects SET name = ? WHERE id = ?", (name, project_id))
            if settings is not None:
                db.execute("UPDATE projects SET settings = ? WHERE id = ?", (json.dumps(settings), project_id))

    def delete_project(self, project_id: str) -> None:
        with self.connect() as db:
            db.execute("DELETE FROM chunks_fts WHERE project_id = ?", (project_id,))
            db.execute("DELETE FROM projects WHERE id = ?", (project_id,))  # cascades to everything else

    # --- folders ---------------------------------------------------------------------------------

    def add_folder(self, project_id: str, path: str, excluded: list[str], approved: list[str]) -> None:
        with self.connect() as db:
            db.execute("INSERT OR REPLACE INTO folders VALUES (?, ?, ?, ?, ?)",
                       (project_id, path, json.dumps(excluded), json.dumps(approved), now()))

    def folders(self, project_id: str) -> list[FolderRecord]:
        with self.connect() as db:
            rows = db.execute("SELECT path, excluded, approved, added_at FROM folders WHERE project_id = ? "
                              "ORDER BY path", (project_id,)).fetchall()
        return [FolderRecord(p, json.loads(e), json.loads(ap), a) for p, e, ap, a in rows]

    def set_excluded(self, project_id: str, path: str, excluded: list[str]) -> None:
        with self.connect() as db:
            db.execute("UPDATE folders SET excluded = ? WHERE project_id = ? AND path = ?",
                       (json.dumps(excluded), project_id, path))

    def remove_folder(self, project_id: str, path: str) -> None:
        with self.connect() as db:
            db.execute("DELETE FROM folders WHERE project_id = ? AND path = ?", (project_id, path))

    # --- files seen on disk ----------------------------------------------------------------------

    def files(self, project_id: str) -> dict[str, FileRecord]:
        with self.connect() as db:
            rows = db.execute("SELECT path, mtime, size, content_hash, document_id, status, message "
                              "FROM files WHERE project_id = ?", (project_id,)).fetchall()
        return {row[0]: FileRecord(*row) for row in rows}

    def put_file(self, project_id: str, record: FileRecord) -> None:
        with self.connect() as db:
            db.execute("INSERT OR REPLACE INTO files VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                       (project_id, record.path, record.mtime, record.size, record.content_hash,
                        record.document_id, record.status, record.message))

    def remove_file(self, project_id: str, path: str) -> None:
        with self.connect() as db:
            db.execute("DELETE FROM files WHERE project_id = ? AND path = ?", (project_id, path))

    def files_using(self, project_id: str, document_id: str) -> int:
        with self.connect() as db:
            return db.execute("SELECT COUNT(*) FROM files WHERE project_id = ? AND document_id = ?",
                              (project_id, document_id)).fetchone()[0]

    # --- documents, keyword index, facts ---------------------------------------------------------

    def add_document(self, project_id: str, record: DocumentRecord, chunks: list[tuple[str, str]],
                     facts: list[Fact]) -> None:
        """Document row, its passages in the keyword index and its facts, in one transaction."""
        with self.connect() as db:
            db.execute("INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                       (project_id, record.id, record.filename, record.file_type, record.size_bytes, record.chunks,
                        record.content_hash, record.added_at or now(), record.path))
            db.executemany("INSERT INTO chunks_fts (text, project_id, document_id, chunk_id) VALUES (?, ?, ?, ?)",
                           [(text, project_id, record.id, chunk_id) for chunk_id, text in chunks])
            db.executemany("INSERT INTO facts VALUES (?, ?, ?, ?, ?, ?, ?)",
                           [(project_id, record.id, f.kind, f.value, f.sentence, f.source, f.location)
                            for f in facts])

    def document_by_hash(self, project_id: str, content_hash: str) -> DocumentRecord | None:
        with self.connect() as db:
            row = db.execute("SELECT id, filename, file_type, size_bytes, chunks, content_hash, added_at, path "
                             "FROM documents WHERE project_id = ? AND content_hash = ?",
                             (project_id, content_hash)).fetchone()
        return DocumentRecord(*row) if row else None

    def documents(self, project_id: str) -> list[DocumentRecord]:
        with self.connect() as db:
            rows = db.execute("SELECT id, filename, file_type, size_bytes, chunks, content_hash, added_at, path "
                              "FROM documents WHERE project_id = ? ORDER BY filename COLLATE NOCASE",
                              (project_id,)).fetchall()
        return [DocumentRecord(*row) for row in rows]

    def remove_document(self, project_id: str, document_id: str) -> None:
        with self.connect() as db:
            db.execute("DELETE FROM chunks_fts WHERE project_id = ? AND document_id = ?", (project_id, document_id))
            db.execute("DELETE FROM facts WHERE project_id = ? AND document_id = ?", (project_id, document_id))
            db.execute("DELETE FROM documents WHERE project_id = ? AND id = ?", (project_id, document_id))
            db.execute("DELETE FROM files WHERE project_id = ? AND document_id = ?", (project_id, document_id))

    def keyword_search(self, project_id: str, match: str, limit: int) -> list[str]:
        """Chunk ids ranked by BM25 for an FTS5 match expression."""
        with self.connect() as db:
            try:
                rows = db.execute("SELECT chunk_id FROM chunks_fts WHERE chunks_fts MATCH ? AND project_id = ? "
                                  "ORDER BY bm25(chunks_fts) LIMIT ?", (match, project_id, limit)).fetchall()
            except sqlite3.OperationalError:  # a query FTS5 can't parse: keyword search just finds nothing
                return []
        return [row[0] for row in rows]

    def facts(self, project_id: str, kind: str = "date") -> list[Fact]:
        with self.connect() as db:
            rows = db.execute("SELECT kind, value, sentence, source, location, document_id FROM facts "
                              "WHERE project_id = ? AND kind = ? ORDER BY value", (project_id, kind)).fetchall()
        return [Fact(*row) for row in rows]

    # --- chats -----------------------------------------------------------------------------------

    def add_chat(self, project_id: str, title: str) -> int:
        with self.connect() as db:
            return db.execute("INSERT INTO chats (project_id, title, updated_at) VALUES (?, ?, ?)",
                              (project_id, title, now())).lastrowid

    def chats(self, project_id: str) -> list[ChatRecord]:
        with self.connect() as db:
            rows = db.execute("SELECT id, title, updated_at FROM chats WHERE project_id = ? "
                              "ORDER BY updated_at DESC, id DESC", (project_id,)).fetchall()
        return [ChatRecord(*row) for row in rows]

    def chat_project(self, chat_id: int) -> str | None:
        with self.connect() as db:
            row = db.execute("SELECT project_id FROM chats WHERE id = ?", (chat_id,)).fetchone()
        return row[0] if row else None

    def add_message(self, chat_id: int, role: str, payload: dict) -> None:
        with self.connect() as db:
            db.execute("INSERT INTO messages (chat_id, role, payload) VALUES (?, ?, ?)",
                       (chat_id, role, json.dumps(payload)))
            db.execute("UPDATE chats SET updated_at = ? WHERE id = ?", (now(), chat_id))

    def messages(self, chat_id: int) -> list[dict]:
        with self.connect() as db:
            rows = db.execute("SELECT role, payload FROM messages WHERE chat_id = ? ORDER BY id", (chat_id,)).fetchall()
        return [{"role": role, **json.loads(payload)} for role, payload in rows]

    def rename_chat(self, chat_id: int, title: str) -> None:
        with self.connect() as db:
            db.execute("UPDATE chats SET title = ? WHERE id = ?", (title, chat_id))

    def delete_chat(self, chat_id: int) -> None:
        with self.connect() as db:
            db.execute("DELETE FROM chats WHERE id = ?", (chat_id,))

    # --- embedding cache -------------------------------------------------------------------------

    def cached_vectors(self, keys: list[str]) -> dict[str, list[float]]:
        if not keys:
            return {}
        with self.connect() as db:
            found = {}
            for start in range(0, len(keys), 500):
                part = keys[start:start + 500]
                rows = db.execute(f"SELECT key, vector FROM embedding_cache WHERE key IN ({','.join('?' * len(part))})",
                                  part).fetchall()
                found.update({k: json.loads(v) for k, v in rows})
        return found

    def cache_vectors(self, items: dict[str, list[float]]) -> None:
        with self.connect() as db:
            db.executemany("INSERT OR IGNORE INTO embedding_cache VALUES (?, ?)",
                           [(k, json.dumps(v)) for k, v in items.items()])
