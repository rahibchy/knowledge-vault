"""The vault: one object the CLI and the web app both use."""

import hashlib
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path, PurePath

from . import loaders, rag
from .catalog import Catalog, DocumentRecord
from .config import Settings, load_settings
from .llm import LLM
from .store import Embedder, MiniLMEmbedder, VectorStore, build_chunks

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"


@dataclass
class ImportResult:
    filename: str
    status: str  # "added", "duplicate" or "error"
    message: str
    chunks: int = 0


@dataclass
class Answer:
    text: str
    cited: list[rag.Passage] = field(default_factory=list)      # passages the answer cites with [n]
    retrieved: list[rag.Passage] = field(default_factory=list)  # everything the model was shown


class Vault:
    def __init__(self, settings: Settings | None = None, embedder: Embedder | None = None, llm=None):
        self.settings = settings or load_settings()
        self.catalog = Catalog(self.settings.data_dir / "catalog.db")
        self.store = VectorStore(self.settings.data_dir / "vectors", embedder or MiniLMEmbedder())
        self.llm = llm or LLM(self.settings.model)  # default model; each call can pass its own

    # --- documents -------------------------------------------------------------------------------

    def add_bytes(self, filename: str, data: bytes) -> ImportResult:
        filename = PurePath(filename).name
        content_hash = hashlib.sha256(data).hexdigest()

        existing = self.catalog.has_hash(content_hash)
        if existing:
            return ImportResult(filename, "duplicate", f"Already in the vault as {existing}.")

        document_id = content_hash[:16]
        try:
            sections = loaders.load(filename, data)
            if not sections:
                raise ValueError("No text could be extracted (is it a scanned image?).")
            chunks = build_chunks(sections, document_id, filename)

            # Index first, record second: if indexing fails nothing is recorded, so the import can be retried.
            self.store.add(chunks)
            try:
                self.catalog.add(DocumentRecord(
                    id=document_id,
                    filename=filename,
                    file_type=PurePath(filename).suffix.lower().lstrip("."),
                    size_bytes=len(data),
                    chunks=len(chunks),
                    content_hash=content_hash,
                    added_at=datetime.now().isoformat(timespec="seconds"),
                    content="\n\n".join(s.text for s in sections),
                ))
            except Exception:
                self.store.delete(document_id)  # never leave chunks the catalog doesn't know about
                raise
        except Exception as error:
            return ImportResult(filename, "error", str(error))

        return ImportResult(filename, "added", f"Added {len(chunks)} passages.", len(chunks))

    def add_file(self, path: str | Path) -> ImportResult:
        path = Path(str(path).strip().strip('"')).expanduser().resolve()
        if not path.is_file():
            return ImportResult(path.name, "error", f"File not found: {path}")
        return self.add_bytes(path.name, path.read_bytes())

    def add_files(self, paths: list[str | Path]) -> list[ImportResult]:
        return [self.add_file(path) for path in paths]

    def add_samples(self) -> list[ImportResult]:
        return [
            self.add_file(path)
            for path in sorted(SAMPLES_DIR.iterdir())
            if path.suffix.lower() in loaders.LOADERS
        ]

    def documents(self) -> list[DocumentRecord]:
        return self.catalog.all()

    def remove(self, document_id: str) -> None:
        # Vectors first: if this fails the document is still listed and the user can try again.
        self.store.delete(document_id)
        self.catalog.remove(document_id)

    # --- questions -------------------------------------------------------------------------------

    def retrieve(self, question: str) -> list[rag.Passage]:
        hits = self.store.search(question, self.settings.top_k)
        return rag.to_passages(hits, self.settings.min_relevance)

    def ask(self, question: str, llm=None) -> Answer:
        passages = self.retrieve(question)
        if not passages:  # nothing relevant: say so without calling the model or inventing sources
            return Answer(rag.NOT_FOUND)
        text = (llm or self.llm).complete(rag.build_prompt(question, passages)).strip()
        return Answer(text, rag.cited(text, passages), passages)

    def ask_stream(self, question: str, llm=None) -> tuple[list[rag.Passage], Iterator[str] | None]:
        """Passages now, answer tokens as they arrive (None if nothing relevant was found)."""
        passages = self.retrieve(question)
        if not passages:
            return [], None
        return passages, (llm or self.llm).stream(rag.build_prompt(question, passages))
