from functools import lru_cache
from pathlib import Path

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document as LangChainDocument
from langchain_text_splitters import RecursiveCharacterTextSplitter

from document_loader import Section

# Stored next to the project, not wherever the app happens to be launched from.
VECTOR_DB_PATH = Path(__file__).resolve().parent.parent / "vector_db"

TOP_K = 4


@lru_cache(maxsize=1)
def create_embedding_model():
    """Load the embedding model once per process; it is the slowest part of start-up."""
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")


def create_vector_store(embeddings=None) -> Chroma:
    client = chromadb.PersistentClient(
        path=str(VECTOR_DB_PATH),
        settings=chromadb.Settings(anonymized_telemetry=False),  # keep the "nothing leaves your machine" promise
    )

    return Chroma(
        client=client,
        collection_name="knowledge_vault",
        embedding_function=embeddings or create_embedding_model(),
        collection_metadata={"hnsw:space": "cosine"},
    )


def create_text_splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
    )


def build_chunks(
    sections: list[Section],
    document_id: str,
    source: str,
) -> list[LangChainDocument]:
    """Split a document into chunks that remember their document, file and (for PDFs) page."""
    splitter = create_text_splitter()

    documents = [
        LangChainDocument(
            page_content=section.text,
            metadata={"document_id": document_id, "source": source, **section.metadata},
        )
        for section in sections
        if section.text.strip()
    ]

    return splitter.split_documents(documents)


def add_document_to_vector_store(
    sections: list[Section],
    document_id: str,
    source: str,
    vector_store: Chroma | None = None,
) -> int:
    """Index a document. Chunk ids are derived from the document id, so a retry overwrites instead of duplicating."""
    vector_store = vector_store or create_vector_store()

    chunks = build_chunks(sections, document_id, source)

    if not chunks:
        raise ValueError("No text could be extracted from this document.")

    vector_store.add_documents(
        chunks,
        ids=[f"{document_id}:{index}" for index in range(len(chunks))],
    )

    return len(chunks)


def delete_document_from_vector_store(document_id: str, vector_store: Chroma | None = None) -> None:
    vector_store = vector_store or create_vector_store()

    vector_store.delete(where={"document_id": document_id})


def search(
    question: str,
    vector_store: Chroma | None = None,
    k: int = TOP_K,
) -> list[tuple[LangChainDocument, float]]:
    """Most relevant chunks with a relevance score from 0 (unrelated) to 1 (identical)."""
    vector_store = vector_store or create_vector_store()

    return vector_store.similarity_search_with_relevance_scores(question, k=k)
