import hashlib
import math
import re

import pytest
from langchain_core.embeddings import Embeddings

import database
import vector_store


class WordOverlapEmbeddings(Embeddings):
    """Stand-in for the real model: texts sharing words get similar vectors. No download, no network."""

    size = 256

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.size
        for word in re.findall(r"[a-z]{3,}", text.lower()):
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.size] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    def embed_documents(self, texts):
        return [self._embed(t) for t in texts]

    def embed_query(self, text):
        return self._embed(text)


@pytest.fixture
def vault(tmp_path, monkeypatch):
    """A throwaway database and vector store using the fake embeddings."""
    monkeypatch.setattr(database, "DATABASE_NAME", tmp_path / "vault.db")
    monkeypatch.setattr(vector_store, "VECTOR_DB_PATH", tmp_path / "vector_db")
    monkeypatch.setattr(vector_store, "create_embedding_model", lambda: WordOverlapEmbeddings())
    database.create_database()
    return tmp_path


class FakeLLM:
    def __init__(self, reply: str):
        self.reply = reply
        self.prompts = []

    def invoke(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.reply
