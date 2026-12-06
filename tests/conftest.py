import hashlib
import math
import re
from dataclasses import replace

import pytest

from knowledge_vault.config import load_settings
from knowledge_vault.llm import Status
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

    def status(self):
        return Status(self.ready, "fake model" if self.ready else "no model")

    def complete(self, prompt):
        self.prompts.append(prompt)
        return self.reply

    def stream(self, prompt):
        self.prompts.append(prompt)
        yield from re.findall(r"\S+\s*", self.reply)


@pytest.fixture
def settings(tmp_path):
    return replace(load_settings(), data_dir=tmp_path / "data", top_k=5, min_relevance=0.3, demo_mode=False)


@pytest.fixture
def llm():
    return FakeLLM("Twenty days [1].")


@pytest.fixture
def vault(settings, llm):
    return Vault(settings, embedder=FakeEmbedder(), llm=llm)
