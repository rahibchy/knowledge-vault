"""Chunking, embeddings and the Chroma vector store."""

import hashlib
import importlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from langchain_text_splitters import RecursiveCharacterTextSplitter

from .loaders import Section

CHUNK_SIZE = 700       # characters; well inside MiniLM's 256-token window
CHUNK_OVERLAP = 100


class Embedder(Protocol):
    def __call__(self, texts: list[str]) -> list[list[float]]: ...


VC_REDIST_URL = "https://aka.ms/vs/17/release/vc_redist.x64.exe"


class SetupError(RuntimeError):
    """Something on this machine is missing. The message says how to fix it."""


def require_native_libraries(importer=importlib.import_module) -> None:
    """Chroma and ONNX Runtime ship compiled code. Turn a cryptic import failure into an instruction."""
    for module in ("onnxruntime", "chromadb"):
        try:
            importer(module)
        except ImportError as error:
            if "DLL load failed" in str(error):
                raise SetupError(
                    "Windows is missing the Microsoft Visual C++ Redistributable, which the embedding engine needs. "
                    f"Install it from {VC_REDIST_URL} and start KnowledgeVault again."
                ) from error
            raise SetupError(f"A required package is missing ({error}). Run: pip install -r requirements.txt") from error


class MiniLMEmbedder:
    """all-MiniLM-L6-v2 through ONNX Runtime (bundled with Chroma): no PyTorch, about 80 MB downloaded once."""

    def __init__(self):
        require_native_libraries()
        from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

        self._model = ONNXMiniLM_L6_V2()

    def __call__(self, texts: list[str]) -> list[list[float]]:
        return [list(map(float, vector)) for vector in self._model(texts)]


@dataclass
class Chunk:
    id: str
    text: str
    metadata: dict


@dataclass
class Hit:
    text: str
    metadata: dict
    score: float  # cosine similarity: 1 = same meaning, 0 = unrelated
    id: str = ""


def location(metadata: dict) -> str:
    """Human-readable place in the source file, e.g. 'page 3' or 'Enterprise plan'."""
    for key, label in (("page", "page"), ("slide", "slide"), ("row", "row")):
        if metadata.get(key):
            return f"{label} {metadata[key]}"
    return metadata.get("section") or ""


def build_chunks(sections: list[Section], document_id: str, filename: str) -> list[Chunk]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks: list[Chunk] = []
    for section in sections:
        for piece in splitter.split_text(section.text):
            metadata = {"document_id": document_id, "source": filename, **section.metadata}
            chunks.append(Chunk(f"{document_id}:{len(chunks)}", piece, metadata))
    return chunks


def embedding_text(chunk: Chunk) -> str:
    """Prefix each chunk with its file and heading, so a passage like 'It costs $49' still matches 'Pro plan price'."""
    where = location(chunk.metadata)
    header = f"{chunk.metadata['source']}" + (f" > {where}" if where else "")
    return f"{header}\n{chunk.text}"


class CachedEmbedder:
    """Remembers the vector of every passage it has embedded, so the same text in another project or a re-synced
    file is not embedded twice. Keyed by the passage text, so a cached vector can never belong to other text."""

    def __init__(self, embedder: Embedder, database, model_name: str = "minilm-l6-v2"):
        self._embed, self._db, self._model = embedder, database, model_name

    def _key(self, text: str) -> str:
        return hashlib.sha256(f"{self._model}|{text}".encode()).hexdigest()

    def __call__(self, texts: list[str]) -> list[list[float]]:
        keys = [self._key(t) for t in texts]
        cached = self._db.cached_vectors(keys)
        missing = [i for i, k in enumerate(keys) if k not in cached]
        if missing:
            vectors = self._embed([texts[i] for i in missing])
            fresh = {keys[i]: v for i, v in zip(missing, vectors)}
            self._db.cache_vectors(fresh)
            cached.update(fresh)
        return [cached[k] for k in keys]

    def query(self, text: str) -> list[float]:
        return self._embed([text])[0]  # questions are not worth caching

    def uncached(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts)


class VectorStore:
    """One Chroma database; one collection per project, so projects are separate indexes, not a shared filter."""

    def __init__(self, path: Path):
        require_native_libraries()
        import chromadb

        self._path = path
        path.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(path),
            settings=chromadb.Settings(anonymized_telemetry=False),  # nothing leaves the machine
        )

    def index(self, project_id: str) -> "ProjectIndex":
        collection = self._client.get_or_create_collection(
            f"project-{project_id}", metadata={"hnsw:space": "cosine"}, embedding_function=None
        )
        return ProjectIndex(collection)

    def reopen(self, project_id: str) -> "ProjectIndex":
        """Another process changed the index files, and this one still has the old ones in memory."""
        from chromadb.api.client import SharedSystemClient

        SharedSystemClient.clear_system_cache()
        self.__init__(self._path)
        return self.index(project_id)

    def drop(self, project_id: str) -> None:
        try:
            self._client.delete_collection(f"project-{project_id}")
        except Exception:  # already gone
            pass


class ProjectIndex:
    def __init__(self, collection):
        self._collection = collection

    def add(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        for start in range(0, len(chunks), 64):
            batch = chunks[start:start + 64]
            self._collection.upsert(  # upsert: re-importing after a failure overwrites instead of duplicating
                ids=[c.id for c in batch],
                documents=[c.text for c in batch],
                metadatas=[c.metadata for c in batch],
                embeddings=vectors[start:start + 64],
            )

    def delete(self, document_id: str) -> None:
        self._collection.delete(where={"document_id": document_id})

    def count(self) -> int:
        return self._collection.count()

    def search(self, vector: list[float], k: int) -> list[Hit]:
        if self.count() == 0:
            return []
        result = self._collection.query(
            query_embeddings=[vector], n_results=min(k, self.count()),
            include=["documents", "metadatas", "distances"],
        )
        return [
            Hit(text, metadata, round(1.0 - distance, 4), chunk_id)
            for chunk_id, text, metadata, distance in zip(
                result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
            )
        ]

    def read(self, ids: list[str]) -> list[tuple[str, dict]]:
        """(text, metadata) of passages by id, in the order asked for; missing ids are skipped."""
        if not ids:
            return []
        result = self._collection.get(ids=ids, include=["documents", "metadatas"])
        found = {i: (text, metadata) for i, text, metadata in zip(result["ids"], result["documents"], result["metadatas"])}
        return [found[i] for i in ids if i in found]

    def get(self, ids: list[str], vector: list[float]) -> list[Hit]:
        """Passages by id, scored against a question vector (for passages found by keyword search)."""
        if not ids:
            return []
        result = self._collection.get(ids=ids, include=["documents", "metadatas", "embeddings"])
        hits = []
        for chunk_id, text, metadata, embedding in zip(
                result["ids"], result["documents"], result["metadatas"], result["embeddings"]):
            hits.append(Hit(text, metadata, round(cosine(vector, embedding), 4), chunk_id))
        return hits


def cosine(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0
