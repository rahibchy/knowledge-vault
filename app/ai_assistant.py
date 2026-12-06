import re
from dataclasses import dataclass
from functools import lru_cache

from vector_store import search

# Chunks scoring below this are treated as unrelated to the question.
MIN_RELEVANCE = 0.25

NOT_FOUND = "I couldn't find that in your documents."


@dataclass
class Passage:
    number: int
    text: str
    source: str
    page: int | None
    score: float

    @property
    def label(self) -> str:
        return f"{self.source}, page {self.page}" if self.page else self.source


@dataclass
class Answer:
    text: str
    cited: list[Passage]        # passages the answer explicitly cites with [n]
    retrieved: list[Passage]    # everything the model was shown


@lru_cache(maxsize=1)
def create_ai_model():
    from langchain_ollama import OllamaLLM

    return OllamaLLM(model="llama3.2")


def build_prompt(question: str, passages: list[Passage]) -> str:
    context = "\n\n".join(f"[{p.number}] ({p.label})\n{p.text}" for p in passages)

    return f"""You answer questions using only the numbered passages below.

Rules:
- Use only facts stated in the passages. Do not use outside knowledge.
- After each fact, cite the passage it came from, like [1] or [2].
- If the passages do not contain the answer, reply exactly: {NOT_FOUND}

Passages:
{context}

Question: {question}

Answer:"""


def cited_numbers(answer: str) -> set[int]:
    return {int(n) for n in re.findall(r"\[(\d+)\]", answer)}


def ask_knowledge_vault(question: str, llm=None, vector_store=None) -> Answer:
    """Answer a question from the stored documents, citing the passages used."""
    results = search(question, vector_store=vector_store)

    passages = [
        Passage(
            number=index,
            text=chunk.page_content,
            source=chunk.metadata.get("source", "unknown"),
            page=chunk.metadata.get("page"),
            score=score,
        )
        for index, (chunk, score) in enumerate(
            [(chunk, score) for chunk, score in results if score >= MIN_RELEVANCE],
            start=1,
        )
    ]

    # Nothing relevant: say so without calling the model, and without pretending to have sources.
    if not passages:
        return Answer(NOT_FOUND, cited=[], retrieved=[])

    response = (llm or create_ai_model()).invoke(build_prompt(question, passages)).strip()

    if NOT_FOUND.lower().rstrip(".") in response.lower():
        return Answer(response, cited=[], retrieved=passages)

    numbers = cited_numbers(response)
    cited = [p for p in passages if p.number in numbers]

    return Answer(response, cited=cited, retrieved=passages)
