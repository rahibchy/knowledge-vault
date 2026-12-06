"""Chunking, embeddings and the Chroma vector store."""

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from langchain_text_splitters import RecursiveCharacterTextSplitter

from .loaders import Section

CHUNK_SIZE = 700       # characters; well inside MiniLM's 256-token window
CHUNK_OVERLAP = 100
COLLECTION = "knowledge_vault_v2"


class Embedder(Protocol):
    def __call__(self, texts: list[str]) -> list[list[float]]: ...


class MiniLMEmbedder:
    """all-MiniLM-L6-v2 through ONNX Runtime (bundled with Chroma): no PyTorch, about 80 MB downloaded once."""

    def __init__(self):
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


class VectorStore:
    def __init__(self, path: Path, embedder: Embedder):
        import chromadb

        path.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(path),
            settings=chromadb.Settings(anonymized_telemetry=False),  # nothing leaves the machine
        )
        self._collection = self._client.get_or_create_collection(
            COLLECTION, metadata={"hnsw:space": "cosine"}, embedding_function=None
        )
        self._embed = embedder

    def add(self, chunks: list[Chunk]) -> None:
        for start in range(0, len(chunks), 64):
            batch = chunks[start:start + 64]
            self._collection.upsert(  # upsert: re-importing after a failure overwrites instead of duplicating
                ids=[c.id for c in batch],
                documents=[c.text for c in batch],
                metadatas=[c.metadata for c in batch],
                embeddings=self._embed([embedding_text(c) for c in batch]),
            )

    def delete(self, document_id: str) -> None:
        self._collection.delete(where={"document_id": document_id})

    def count(self) -> int:
        return self._collection.count()

    def search(self, query: str, k: int) -> list[Hit]:
        if self.count() == 0:
            return []
        result = self._collection.query(
            query_embeddings=self._embed([query]),
            n_results=min(k, self.count()),
            include=["documents", "metadatas", "distances"],
        )
        return [
            Hit(text, metadata, round(1.0 - distance, 4))
            for text, metadata, distance in zip(
                result["documents"][0], result["metadatas"][0], result["distances"][0]
            )
        ]
