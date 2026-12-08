import hashlib
import math
import re
from dataclasses import replace

import pytest

from knowledge_vault.config import load_settings
from knowledge_vault.llm import Status
from knowledge_vault.store import VectorStore
from knowledge_vault.vault import Vault


class FakeEmbedder:
    """Stand-in for MiniLM: texts that share words get similar vectors. No download, no network."""

    size = 256

    def __call__(self, texts):
        return [self._embed(t) for t in texts]

    def _embed(self, text):
        vector = [0.0] * self.size
        for word in re.findall(r"[a-z]{3,}", text.lower()):
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.size] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]


class FakeLLM:
    def __init__(self, reply="", ready=True):
        self.reply = reply
        self.ready = ready
        self.prompts = []
        self.systems = []

    def status(self):
        return Status(self.ready, "fake model" if self.ready else "no model")

    def complete(self, prompt):
        self.prompts.append(prompt)
        return self.reply

    def stream(self, prompt, system=None, max_tokens=None):
        self.prompts.append(prompt)
        self.systems.append(system)
        yield from re.findall(r"\S+\s*", self.reply)


@pytest.fixture
def settings(tmp_path):
    return replace(load_settings(), data_dir=tmp_path / "data", top_k=3, min_relevance=0.3, demo_mode=False)


@pytest.fixture
def llm():
    return FakeLLM("Twenty days [1].")


@pytest.fixture
def vault(settings, llm):
    return Vault(settings, embedder=FakeEmbedder(), llm=llm)


@pytest.fixture
def project(vault):
    return vault.create_project("Test")


@pytest.fixture(scope="session")
def chroma_client(tmp_path_factory):
    import chromadb

    return chromadb.PersistentClient(path=str(tmp_path_factory.mktemp("chroma")),
                                     settings=chromadb.Settings(anonymized_telemetry=False))


@pytest.fixture(autouse=True)
def shared_chroma(chroma_client, monkeypatch):
    """Starting Chroma takes over a second. Every vault shares one client; collections are named by project id,
    which is random per project, so tests still don't see each other's data."""
    monkeypatch.setattr(VectorStore, "__init__", lambda self, path: setattr(self, "_client", chroma_client))


@pytest.fixture(autouse=True)
def fast_sqlite(monkeypatch):
    """Tests throw their data away, so skip the disk syncs that make every SQLite commit slow on Windows."""
    import sqlite3

    from knowledge_vault import storage

    real_connect = sqlite3.connect

    def connect(*args, **kwargs):
        connection = real_connect(*args, **kwargs)
        connection.execute("PRAGMA synchronous = OFF")
        connection.execute("PRAGMA journal_mode = MEMORY")
        return connection

    monkeypatch.setattr(storage.sqlite3, "connect", connect)
