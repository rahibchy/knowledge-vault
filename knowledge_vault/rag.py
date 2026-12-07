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


# A web summary states its facts in words the question may not share ("won" vs "were crowned the champions"),
# so keyword trimming would cut them. Web lookups are already slow; reading a longer passage costs a few seconds.
WEB_FOCUS = 1500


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
- When a passage lists ranges or bands, find the one range the number in the question falls into and use only that line (for example, a 7 kg parcel belongs in "over 5 kg up to 20 kg", not in "up to 5 kg").
- After each fact, cite its passage like [1].
- Answer in one to three sentences.
- If the passages do not contain the answer, reply exactly: {NOT_FOUND}"""


# --- ranges and limits, worked out in code -------------------------------------------------------
# Small models often pick the wrong row of a table like "below 99% but at least 95%: 25% credit". When the
# question contains a number, find the line whose range contains it, and tell the model which line applies.

_N = r"[$£€]?(\d+(?:,\d{3})*(?:\.\d+)?)\s*(%?)"
_BOUNDS = [  # (pattern, kind): how the question's number must relate to the stated bound
    (re.compile(_N + r"\s*(?:to|-|–)\s*" + _N, re.I), "range"),
    (re.compile(r"\b(?:below|under|less than|fewer than)\s+" + _N, re.I), "<"),
    (re.compile(r"\b(?:up to|at most|no more than|within(?: the first)?)\s+" + _N, re.I), "<="),
    (re.compile(r"\b(?:at least|minimum of)\s+" + _N, re.I), ">="),
    (re.compile(r"\b(?:above|over|more than|after|beyond)\s+" + _N, re.I), ">"),
]
_QUESTION_NUMBER = re.compile(r"(?<![\w.])" + _N)


def _number(text: str) -> float:
    return float(text.replace(",", ""))


def _unit(text: str, start: int, end: int) -> str:
    """The word that names what a number counts: the next word ("10 days"), else the previous ("month 20")."""
    after = re.match(r"\s*([A-Za-z]+)", text[end:])
    before = re.search(r"([A-Za-z]+)\s*$", text[:start])
    word = (after or before).group(1).lower() if (after or before) else ""
    return word[:-1] if word.endswith("s") else word


def _conditions(line: str, percent: bool, unit: str) -> list[tuple]:
    """The numeric conditions a line states, in the question's unit (percent, days, months...)."""
    found, taken = [], []
    for pattern, kind in _BOUNDS:
        for m in pattern.finditer(line):
            if any(a < m.end() and m.start() < b for a, b in taken):
                continue  # already part of a longer condition, e.g. "10% to 20%"
            groups = m.groups()
            is_percent = bool(groups[1] or groups[3]) if kind == "range" else bool(groups[1])
            line_unit = _unit(line, m.start(), m.end())
            if is_percent != percent or (not percent and unit and line_unit and line_unit != unit):
                continue
            found.append((kind, _number(groups[0]), _number(groups[2]) if kind == "range" else None))
            taken.append((m.start(), m.end()))
    return found


def _holds(value: float, condition: tuple) -> bool:
    kind, a, b = condition
    return {"range": a <= value <= (b or a), "<": value < a, "<=": value <= a, ">=": value >= a, ">": value > a}[kind]


# A limit the code can't read as a number ("below the commitment"): a line with one can't be confirmed.
_OPEN_BOUND = re.compile(r"\b(?:below|under|less than|fewer than|up to|at most|at least|above|over|more than|"
                         r"beyond)\s+(?:the|a|an|its|their|our|your|this|that)\b", re.I)


def _lines(text: str) -> list[str]:
    """Sentences and table rows. A PDF table often comes out as one line ("1 to 5 days No fee 6 to 15 days 5%
    ... More than 30 days Notice of default"): it is split before each range when there are several, and
    before a limit that starts with a capital letter (a new row, unlike "below 99% but at least 95%")."""
    lines = []
    for line in re.split(r"\n+|(?<=[.!?])\s+(?=[A-Z])", text):
        ranges = [m.start() for m in _BOUNDS[0][0].finditer(line)]
        cuts = set(ranges[1:] if len(ranges) >= 2 else [])
        cuts |= {m.start() for pattern, _ in _BOUNDS[1:] for m in pattern.finditer(line)
                 if m.start() > 0 and line[m.start()].isupper()}
        cuts = [0] + sorted(cuts - {0})
        lines += [line[a:b].strip() for a, b in zip(cuts, cuts[1:] + [len(line)])]
    return [line for line in lines if line]


def _touch(a: float, b: float) -> bool:
    """Two limits meet: the same number, or neighbouring whole numbers ("1 to 5" then "6 to 15")."""
    return a == b or (a.is_integer() and b.is_integer() and abs(a - b) == 1)


def _bands(rows: list[tuple[str, list]]) -> list[tuple[str, list]]:
    """Keep the rows that belong to one set of bands: each shares a limit with another row. A stray rule in the
    same passage ("returned within 21 days", "cancel at least 30 days before renewal") isn't part of the table."""
    limits = [{x for _, a, b in conditions for x in (a, b) if x is not None} for _, conditions in rows]
    return [row for i, row in enumerate(rows)
            if any(_touch(a, b) for j, other in enumerate(limits) if j != i for a in limits[i] for b in other)]


def matching_rows(question: str, passages: list[Passage]) -> list[tuple[str, Passage, str]]:
    """(line, passage, number) for each number in the question that falls in exactly one stated range.
    Only for real tables of ranges: the passage needs at least two lines with conditions in the same unit
    (percent, days, months...), so "month 20" never lands in "more than 12 GB"."""
    matches, seen = [], set()
    for m in _QUESTION_NUMBER.finditer(question):
        value, percent = _number(m.group(1)), bool(m.group(2))
        unit = "" if percent else _unit(question, m.start(), m.end())
        for p in passages:
            rows = _bands([(line, conditions) for line in _lines(p.text)
                           if (conditions := _conditions(line, percent, unit))])
            hits = [line for line, conditions in rows if all(_holds(value, c) for c in conditions)]
            if len(rows) >= 2 and len(hits) == 1 and hits[0] not in seen and not _OPEN_BOUND.search(hits[0]):
                seen.add(hits[0])
                word = re.match(r"\s*([A-Za-z]+)", question[m.end():])
                label = m.group(0).strip() + (f" {word.group(1)}" if word and unit else "")
                matches.append((hits[0], p, label))
    return matches[:2]


def build_prompt(question: str, passages: list[Passage]) -> str:
    # The fixed instructions come first, so a local server can reuse its cache of them between questions.
    context = "\n\n".join(
        f"[{p.number}] ({p.label}{', from the web' if p.origin == 'web' else ''})\n"
        f"{focus(p.text, question, WEB_FOCUS if p.origin == 'web' else 450)}"
        for p in passages
    )
    notes = "".join(f'\nNote: for {number}, the rule that applies is this line of [{p.number}], not the others: "{line}"'
                    for line, p, number in matching_rows(question, passages))
    return f"{INSTRUCTIONS}\n\nPassages:\n{context}\n{notes}\n\nQuestion: {question}\n\nAnswer:"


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
    for line, p, _ in matching_rows(question, passages):  # the row a number in the question falls in comes first
        seen.add(line)
        picked.append((line, p))
    for _, line, p in scored:
        if len(picked) >= limit:
            break
        if line not in seen:
            seen.add(line)
            picked.append((line, p))
        if len(picked) == limit:
            break
    return picked
