"""Retrieval-augmented answering: pick passages, keep the prompt short, cite, and check the answer's figures."""

import re
from dataclasses import dataclass

from .store import Hit, location

NOT_FOUND = "I couldn't find that in your documents."

STOPWORDS = set("""
a about above after again all am an and any are as at be because been before being below between both but by can
could did do does doing down during each few for from further had has have having he her here hers him his how i if
in into is it its itself just me more most my no nor not now of off on once only or other our ours out over own same
she should so some such than that the their them then there these they this those through to too under until up very
was we were what when where which while who whom why will with would you your yours get got much many
""".split())


@dataclass
class Passage:
    number: int
    text: str
    source: str
    where: str
    score: float
    origin: str = "document"   # "document" (from the user's files) or "web"
    url: str = ""

    @property
    def label(self) -> str:
        return f"{self.source}, {self.where}" if self.where else self.source

    def to_dict(self) -> dict:
        return dict(number=self.number, text=self.text, source=self.source, where=self.where, score=self.score,
                    origin=self.origin, url=self.url)


def terms(text: str) -> list[str]:
    """Content words of a question, for keyword search and for picking the sentences that matter."""
    return [w for w in re.findall(r"[A-Za-z0-9][A-Za-z0-9.%$-]*[A-Za-z0-9%]|[A-Za-z0-9]", text.lower())
            if w not in STOPWORDS]


def keyword_query(question: str) -> str:
    """An FTS5 expression: any of the question's content words."""
    words = [w for w in terms(question) if len(w) > 1 or w.isdigit()]
    return " OR ".join(f'"{w}"' for w in dict.fromkeys(words))


def is_specific(word: str) -> bool:
    """Product names, codes and numbers ("Salesforce", "P1", "2027"): words where an exact match matters."""
    return any(c.isdigit() for c in word) or (word[:1].isupper() and not word.isupper() and len(word) > 2) or (
        word.isupper() and len(word) >= 2)


def to_passages(hits: list[Hit], min_relevance: float) -> list[Passage]:
    relevant = [h for h in hits if h.score >= min_relevance]
    return [
        Passage(number, h.text, h.metadata.get("source", "unknown"), location(h.metadata), h.score)
        for number, h in enumerate(relevant, start=1)
    ]


def fuse(vector_hits: list[Hit], keyword_hits: list[Hit], question: str, k: int, min_relevance: float) -> list[Passage]:
    """Reciprocal rank fusion of meaning-based and keyword results.

    A passage must either be similar in meaning (cosine >= min_relevance) or match a specific term of the
    question exactly (a name, code or number) while still being somewhat related. That keeps off-topic
    questions answered with "not found" while catching exact terms like "P1" that embeddings miss.
    """
    specific = {w.lower() for w in re.findall(r"[A-Za-z0-9][\w.-]*", question) if is_specific(w) and w.lower() not in STOPWORDS}
    scores: dict[str, float] = {}
    by_id: dict[str, Hit] = {}
    for hits in (vector_hits, keyword_hits):
        for rank, hit in enumerate(hits):
            scores[hit.id] = scores.get(hit.id, 0.0) + 1.0 / (60 + rank)
            by_id[hit.id] = hit

    def admitted(hit: Hit) -> bool:
        if hit.score >= min_relevance:
            return True
        text = hit.text.lower()
        return hit.score >= min_relevance - 0.1 and any(re.search(rf"\b{re.escape(w)}\b", text) for w in specific)

    ranked = sorted((by_id[i] for i in scores if admitted(by_id[i])), key=lambda h: scores[h.id], reverse=True)
    return [
        Passage(number, h.text, h.metadata.get("source", "unknown"), location(h.metadata), h.score)
        for number, h in enumerate(ranked[:k], start=1)
    ]


def focus(text: str, question: str, limit: int = 450) -> str:
    """The part of a passage that matters for this question, so the model reads less (reading is the slow part
    on a laptop CPU). Short passages are kept whole; long ones keep their best-matching lines in order."""
    if len(text) <= limit:
        return text
    words = set(terms(question))
    pieces = [p.strip() for p in re.split(r"(?<=[.!?])\s+|\n+", text) if p.strip()]

    def score(piece: str) -> float:
        piece_words = set(terms(piece))
        return len(words & piece_words) + 0.5 * bool(re.search(r"\d", piece))

    ranked = sorted(range(len(pieces)), key=lambda i: score(pieces[i]), reverse=True)
    keep, size = set(), 0
    for i in ranked:
        if size + len(pieces[i]) > limit and keep:
            continue
        keep.add(i)
        size += len(pieces[i]) + 1
    return " ".join(("" if i - 1 in keep or i == 0 else "... ") + pieces[i] for i in sorted(keep))


INSTRUCTIONS = f"""Answer the question using only the numbered passages.

Rules:
- Use only facts stated in the passages. Do not use outside knowledge.
- When a passage lists ranges or bands (for example "below 99% but at least 95%"), find the one range the number in the question falls into, and use only that line.- After each fact, cite its passage like [1].
- Answer in one to three sentences.
- If the passages do not contain the answer, reply exactly: {NOT_FOUND}"""


def build_prompt(question: str, passages: list[Passage]) -> str:
    # The fixed instructions come first, so a local server can reuse its cache of them between questions.
    context = "\n\n".join(
        f"[{p.number}] ({p.label}{', from the web' if p.origin == 'web' else ''})\n{focus(p.text, question)}"
        for p in passages
    )
    return f"{INSTRUCTIONS}\n\nPassages:\n{context}\n\nQuestion: {question}\n\nAnswer:"


def is_refusal(answer: str) -> bool:
    """The model said it couldn't find the answer (and gave none)."""
    return clean(answer).lower().startswith(NOT_FOUND.lower().rstrip("."))


def clean(answer: str) -> str:
    """Small models sometimes answer and then add the "couldn't find" line anyway. Keep the answer only."""
    text = answer.strip()
    marker = NOT_FOUND.rstrip(".")
    position = text.lower().find(marker.lower())
    if position > 0 and text[:position].strip():
        text = (text[:position] + text[position + len(NOT_FOUND):]).strip()
    return text


def cited(answer: str, passages: list[Passage]) -> list[Passage]:
    """Passages the answer actually cites with [n]. Small models sometimes cite nothing: then this is empty."""
    if is_refusal(answer):
        return []
    numbers = {int(n) for group in re.findall(r"\[([\d,\s]+)\]", answer) for n in re.findall(r"\d+", group)}
    return [p for p in passages if p.number in numbers]


_FIGURE = re.compile(r"[$£€]?\d[\d,]*(?:\.\d+)?\s?%?")


def _figures(text: str) -> set[str]:
    found = set()
    for match in _FIGURE.findall(re.sub(r"\[\d+(?:\s*,\s*\d+)*\]", " ", text)):
        value = match.strip().lstrip("$£€").rstrip("%").replace(",", "").strip()
        if value and not re.fullmatch(r"\d", value):  # single digits ("1 hour", "2 sessions") are too common to check
            found.add(value.rstrip("0").rstrip(".") if "." in value else value)
    return found


def unsupported_figures(answer: str, question: str, passages: list[Passage]) -> list[str]:
    """Numbers in the answer that appear in none of the passages it was given (nor in the question).
    A cheap check that catches the commonest small-model mistake: a figure that isn't in the source."""
    if is_refusal(answer):
        return []
    known = _figures(question)
    for p in passages:
        known |= _figures(p.text)
    return sorted(_figures(answer) - known)


def best_lines(question: str, passages: list[Passage], limit: int = 2) -> list[tuple[str, Passage]]:
    """The lines that match the question best, quoted exactly from the documents. Shown instantly, before (or
    without) a language model."""
    words = set(terms(question))
    scored = []
    for p in passages:
        for line in re.split(r"(?<=[.!?])\s+|\n+", p.text):
            line = line.strip()
            if len(line) < 15:
                continue
            overlap = len(words & set(terms(line)))
            if overlap:
                scored.append((overlap + p.score, line, p))
    scored.sort(key=lambda item: item[0], reverse=True)
    seen, picked = set(), []
    for _, line, p in scored:
        if line not in seen:
            seen.add(line)
            picked.append((line, p))
        if len(picked) == limit:
            break
    return picked
