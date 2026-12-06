"""Retrieval-augmented answering with passage-level citations."""

import re
from dataclasses import dataclass

from .store import Hit, location

NOT_FOUND = "I couldn't find that in your documents."


@dataclass
class Passage:
    number: int
    text: str
    source: str
    where: str
    score: float

    @property
    def label(self) -> str:
        return f"{self.source}, {self.where}" if self.where else self.source


def to_passages(hits: list[Hit], min_relevance: float) -> list[Passage]:
    relevant = [h for h in hits if h.score >= min_relevance]
    return [
        Passage(number, h.text, h.metadata.get("source", "unknown"), location(h.metadata), h.score)
        for number, h in enumerate(relevant, start=1)
    ]


def build_prompt(question: str, passages: list[Passage]) -> str:
    context = "\n\n".join(f"[{p.number}] ({p.label})\n{p.text}" for p in passages)
    return f"""Answer the question using only the numbered passages below.

Rules:
- Use only facts stated in the passages. Do not use outside knowledge.
- After each fact, cite the passage it came from, like [1] or [2].
- Be concise: a short paragraph or a few bullet points.
- If the passages do not contain the answer, reply exactly: {NOT_FOUND}

Passages:
{context}

Question: {question}

Answer:"""


def is_refusal(answer: str) -> bool:
    return NOT_FOUND.lower().rstrip(".") in answer.lower()


def cited(answer: str, passages: list[Passage]) -> list[Passage]:
    """Passages the answer actually cites with [n]. Small models sometimes cite nothing: then this is empty."""
    if is_refusal(answer):
        return []
    numbers = {int(n) for group in re.findall(r"\[([\d,\s]+)\]", answer) for n in re.findall(r"\d+", group)}
    return [p for p in passages if p.number in numbers]
