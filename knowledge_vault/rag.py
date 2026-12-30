"""Retrieval-augmented answering: pick passages, keep the prompt short, cite, and check the answer's figures."""

import difflib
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


def _row_matches(question: str, passages: list[Passage]) -> list[tuple[str, Passage, str, list[str]]]:
    """(row, passage, number, the table's other rows) for each number in the question that falls in exactly one
    stated range. Only for real tables of ranges: the passage needs at least two lines with conditions in the same
    unit (percent, days, months...), so "month 20" never lands in "more than 12 GB"."""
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
                matches.append((hits[0], p, label, [line for line, _ in rows if line != hits[0]]))
    return matches[:2]


def matching_rows(question: str, passages: list[Passage]) -> list[tuple[str, Passage, str]]:
    """(row, passage, number) for each number in the question that falls in exactly one row of a table."""
    return [(line, p, label) for line, p, label, _ in _row_matches(question, passages)]


# --- follow-up questions -------------------------------------------------------------------------
# "What about on Growth?" means nothing alone. Worked out in code (an extra model call would cost seconds):
# a question that leans on the one before is searched together with it.

_OPENER = re.compile(r"^\s*(?:and|but|also|or|so|then|what about|how about|what if|same for)\b", re.I)
# Words that may point back ("cancel it in month 20"), but that standalone questions use all the time ("How much
# does it cost to add an agent?"). Lower case only, so "IT department" doesn't count.
_POINTER = re.compile(r"\b(?:it|its|they|them|their|those|these|that one|this one)\b")


def is_follow_up(question: str) -> bool:
    """Clearly leans on the previous question: starts like "and..." or "what about...", or has too few words of
    its own to be searched alone ("Enterprise?")."""
    return bool(_OPENER.search(question)) or len([w for w in terms(question) if len(w) > 2]) <= 1


def may_refer_back(question: str) -> bool:
    """Uses a word like "it" or "they", which may or may not point to the previous question."""
    return bool(_POINTER.search(question[:1].lower() + question[1:]))


def follow_up_context(question: str, history: list[tuple[str, str]], refers_back: bool = False) -> str:
    """The earlier question(s) this one follows on from, or "" if it stands alone. `history` holds the chat's
    (question, answer) pairs, oldest first; `refers_back` counts a question with "it" or "they" as a follow-up
    (the caller decides, after searching it alone). A chain ("rent?" / "and the deposit?" / "and when is it
    returned?") goes back to the question that stood alone."""
    if not history or not (is_follow_up(question) or refers_back):
        return ""
    earlier = []
    for asked, _ in reversed(history[-3:]):
        earlier.insert(0, asked)
        if not is_follow_up(asked):
            break
    return " ".join(earlier)


# --- summaries of one document ---------------------------------------------------------------------

_SUMMARY = re.compile(r"\b(?:summari[sz]e|summary|sum up|overview|tl;?dr|key points|main points|gist)\b", re.I)
_NOT_A_NAME = {"summarize", "summarise", "summary", "sum", "overview", "key", "points", "main", "gist", "give",
               "document", "file", "doc", "pdf", "please", "short", "brief", "quick", "tl;dr", "tldr"}


def _name_words(filename: str) -> set[str]:
    stem = filename.rsplit(".", 1)[0].lower()
    return {w for w in re.split(r"[\W_]+", stem) if len(w) > 1 and w not in STOPWORDS}


def summary_target(question: str, documents: list[tuple[str, str]]) -> str | None:
    """The id of the document a "summarize my tax letter" question names, if it names exactly one.
    `documents` holds (id, filename) pairs."""
    if not _SUMMARY.search(question):
        return None
    return named_document(question, documents, _NOT_A_NAME)


def named_document(question: str, documents: list[tuple[str, str]], ignore: set[str] = frozenset()) -> str | None:
    """The id of the one document whose filename words the question uses most, or None if none or a tie."""
    words = {w.rstrip("s") for w in terms(question) if w not in ignore}
    scored = sorted(((len(words & {w.rstrip("s") for w in _name_words(name)}), doc_id) for doc_id, name in documents),
                    reverse=True)
    if not scored or scored[0][0] == 0 or (len(scored) > 1 and scored[1][0] == scored[0][0]):
        return None
    return scored[0][1]


SUMMARY_INSTRUCTIONS = """Summarize the document in the numbered passages for its owner.

Rules:
- Use only facts stated in the passages. Do not use outside knowledge.
- Write 3 to 5 bullet points of at most 20 words each: first what the document is, then its key amounts, dates,
  deadlines and conditions, with the exact figures.
- Start with the first bullet point. No introduction, no headings.
- After each point, cite its passage like [1]."""


def build_summary_prompt(filename: str, passages: list[Passage]) -> str:
    context = "\n\n".join(f"[{p.number}] ({p.label})\n{p.text}" for p in passages)
    return f"{SUMMARY_INSTRUCTIONS}\n\nDocument: {filename}\n\nPassages:\n{context}\n\nSummary:"


def build_prompt(question: str, passages: list[Passage], earlier: str = "") -> str:
    """`earlier`: the question(s) this one follows on from, if any."""
    # When a number in the question falls in one row of a table, the table's other rows are left out of what the
    # model reads: a small model told which row applies still sometimes answers from another one.
    matches = _row_matches(question, passages)
    keep = {line for line, *_ in matches}
    left_out: dict[int, list[str]] = {}
    for _, p, _, others in matches:
        left_out.setdefault(p.number, []).extend(row for row in others if row not in keep)

    def shown(p: Passage) -> str:
        text = p.text
        for row in left_out.get(p.number, []):
            text = text.replace(row, "")
        return focus(text, question, WEB_FOCUS if p.origin == "web" else 450)

    # The fixed instructions come first, so a local server can reuse its cache of them between questions.
    context = "\n\n".join(
        f"[{p.number}] ({p.label}{', from the web' if p.origin == 'web' else ''})\n{shown(p)}" for p in passages
    )
    notes = "".join(f'\nNote: {number} falls in this row of [{p.number}], so it is the rule that applies (the '
                    f"table's other rows are left out): \"{line}\"" for line, p, number, _ in matches)
    asked = f"Earlier question in this chat: {earlier}\nQuestion: {question}" if earlier else f"Question: {question}"
    return f"{INSTRUCTIONS}\n\nPassages:\n{context}\n{notes}\n\n{asked}\n\nAnswer:"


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


def finish(answer: str, question: str, passages: list[Passage]) -> str:
    """The model's answer, tidied: a stray "couldn't find" line removed and citations checked."""
    return repair_citations(clean(answer), question, passages)


_CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def repair_citations(answer: str, question: str, passages: list[Passage]) -> str:
    """Small models cite passages that don't exist ("[10]" when there are three) or the wrong one. Each claim's
    figures (amounts, percentages, dates) are checked against the passages: a citation whose passage lacks them
    moves to the one document that has them, a citation to no passage is dropped, and a claim with figures but no
    citation gets one when only one document holds those figures. Claims nothing can confirm are left alone."""
    if not passages or is_refusal(answer):
        return answer
    figures = {p.number: _source_figures(p.text) for p in passages}
    words = {p.number: set(terms(p.text)) for p in passages}
    asked = _figures(question)

    def best(claim: str, cited: list[int]) -> list[int]:
        need = _figures(claim) - asked
        if need:
            if cited and need <= set().union(*(figures[n] for n in cited)):
                return cited
            holders = [p for p in passages if need <= figures[p.number]]
            if holders and len({p.source for p in holders}) == 1:
                return [holders[0].number]
            return cited
        if cited:
            return cited
        claim_words = set(terms(claim))
        overlap = sorted(((len(claim_words & words[p.number]), p.number) for p in passages), reverse=True)
        if overlap[0][0] >= 2 and (len(overlap) == 1 or overlap[0][0] > overlap[1][0]):
            return [overlap[0][1]]
        return []

    out = []
    # Sentences and lines, keeping a citation written after the full stop ("... policy. [1]") with its sentence.
    for sentence in re.split(r"(?<=[.!?])(?=\s)(?![ \t]*\[\d)|(?=\n)", answer):
        groups = list(_CITATION.finditer(sentence))
        if not groups:
            if _figures(sentence) - asked and (numbers := best(sentence, [])):
                body = sentence.rstrip()
                end = len(body) - 1 if body[-1:] in ".!?" else len(body)
                sentence = f"{body[:end]} [{numbers[0]}]{body[end:]}{sentence[len(body):]}"
            out.append(sentence)
            continue
        rebuilt, start = "", 0
        for m in groups:
            before = sentence[start:m.start()]
            cited = [n for n in dict.fromkeys(int(x) for x in re.findall(r"\d+", m.group(1))) if n in figures]
            numbers = best(before if before.strip() else sentence, cited)
            rebuilt += f"{before}[{', '.join(map(str, numbers))}]" if numbers else before.rstrip()
            start = m.end()
        out.append(rebuilt + sentence[start:])
    return "".join(out)


_FIGURE = re.compile(r"[$£€]?\d[\d,]*(?:\.\d+)?\s?%?")


def _figures(text: str) -> set[str]:
    found = set()
    for match in _FIGURE.findall(re.sub(r"\[\d+(?:\s*,\s*\d+)*\]", " ", text)):
        value = match.strip().lstrip("$£€").rstrip("%").replace(",", "").strip()
        if value and not re.fullmatch(r"\d", value):  # single digits ("1 hour", "2 sessions") are too common to check
            found.add(value.rstrip("0").rstrip(".") if "." in value else value)
    return found


_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
_ONES = "one two three four five six seven eight nine".split()
_TEENS = "ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_NUMBER_WORD = re.compile(rf"\b(?:({'|'.join(_TENS)})(?:[- ]({'|'.join(_ONES)}))?|({'|'.join(_TEENS)}))\b", re.I)


def _source_figures(text: str) -> set[str]:
    """A passage's figures, including those written as words ("thirty days"): an answer says "30 days"."""
    # shortcut: ten to ninety-nine only; hundreds and thousands in words would need a real number parser.
    found = _figures(text)
    for tens, ones, teen in _NUMBER_WORD.findall(text):
        if teen:
            found.add(str(10 + _TEENS.index(teen.lower())))
        else:
            found.add(str(20 + 10 * _TENS.index(tens.lower()) + (_ONES.index(ones.lower()) + 1 if ones else 0)))
    return found


def unsupported_figures(answer: str, question: str, passages: list[Passage]) -> list[str]:
    """Numbers in the answer that appear in none of the passages it was given (nor in the question).
    A cheap check that catches the commonest small-model mistake: a figure that isn't in the source."""
    if is_refusal(answer):
        return []
    known = _figures(question)
    for p in passages:
        known |= _source_figures(p.text)
    return sorted(_figures(answer) - known)


_WANTS_FIGURE = re.compile(r"\b(?:how much|how many|how long|how often|when|what date|deadline|fee|cost|price|"
                           r"rate|percent|amount)\b", re.I)


def best_lines(question: str, passages: list[Passage], limit: int = 2) -> list[tuple[str, Passage]]:
    """The lines that match the question best, quoted exactly from the documents. Shown instantly, before (or
    without) a language model."""
    words = set(terms(question))
    wants_figure = bool(_WANTS_FIGURE.search(question))
    scored = []
    for p in passages:
        for line in re.split(r"(?<=[.!?])\s+|\n+", p.text):
            line = line.strip()
            if len(line) < 15:
                continue
            overlap = len(words & set(terms(line)))
            if overlap:
                # "How much is the deposit?" wants "a deposit of $1,725.00", not the heading "Security deposit."
                bonus = 0.5 if wants_figure and re.search(r"\d", line) else 0
                scored.append((overlap + bonus + p.score, line, p))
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


# --- question papers: "answer all the questions" ----------------------------------------------------
# A test or worksheet is not something to look up: each numbered question is a task of its own. Retrieval
# would hand the model three random pieces of the paper, so instead the paper is split into its questions in
# code and the model works through them one at a time, each with its own directions.

QUOTE_MIN_SCORE = 0.40   # below this a passage is a weak match: don't quote a line from it as if it answered

# Only words like these may stand between "answer" and "questions": "answer the security questions on the form"
# is about a form, not a request to sit a test.
_WHICH = r"(?:\W+(?:all|the|of|every|each|these|those|this|its|remaining|rest|following|first|last|next|other|\d+))*"
_ASKED = r"(?:questions?|problems?|q\.?\s*\d+|mcqs?|test|exam|quiz|paper|worksheet)"
_PAPER_TASK = re.compile(
    rf"\b(?:answer|solve|attempt|work out|complete|go through){_WHICH}\W+{_ASKED}\b"
    r"|^\W*(?:all|every)(?: of)? (?:the )?(?:questions|problems|mcqs)\W*$"
    rf"|\banswers? (?:to|for){_WHICH}\W+{_ASKED}\b", re.I)
_TASK_WORDS = ["question", "questions", "answer", "solve"]
_NOT_TYPOS = {"quest", "quests"}


def _without_typos(text: str) -> str:
    """ "Answer all the quesions" means questions: fix near-misses of the few words a paper request needs.
    Real words that start with one ("answered", "questionable") are left alone."""
    def fix(match: re.Match) -> str:
        word = match.group().lower()
        if len(word) < 4 or word in _NOT_TYPOS or any(word.startswith(w) for w in _TASK_WORDS):
            return match.group()
        close = difflib.get_close_matches(word, _TASK_WORDS, n=1, cutoff=0.8)
        return close[0] if close else match.group()
    return re.sub(r"[A-Za-z]+", fix, text)
_ASKED_NUMBERS = re.compile(
    r"\b(?:questions?|q|problems?|nos?|numbers?)\.?\s*#?\s*(\d{1,3}(?:\s*(?:-|–|to|through|and|&|,)\s*\d{1,3})*)\b", re.I)
_FIRST_OR_LAST = re.compile(r"\b(first|last)\s+(\d{1,3})\s+(?:questions|problems)\b", re.I)
_ITEM_START = re.compile(r"(?:(?<=\s)|^)(\d{1,3})\.\s+(?=\S)")
_DIRECTIONS = re.compile(r"Directions? for questions? (\d{1,3})\s*(?:-|–|to|through|and)\s*(\d{1,3})", re.I)
_OPTION = re.compile(r"\(([A-E])\)\s*(.*?)(?=\s*\([A-E]\)|$)", re.S)
_HEADING_TAIL = re.compile(r"(?:\s+(?:[A-Z]{2,}|\d+\s*[–-]\s*\d+))+\s*$")
_CHOICE = re.compile(r"answer\W{0,3}(?:is\W{0,3})?(?:option\W{0,3})?\(?([A-E])\)?(?![\w'’])", re.I)


@dataclass
class PaperQuestion:
    number: int
    text: str            # the question, with its passage and options
    directions: str      # "Directions for questions 25 to 28: ..." that apply to it, if any
    start: int           # where it starts in the document's text
    options: dict        # letter -> option text

    @property
    def is_picture(self) -> bool:
        return not self.options and bool(re.search(r"\bfigures?\b|\bdiagram|\bpicture|\bimage|\bgrid\b", self.text, re.I))


def paper_task(question: str) -> list[int] | None:
    """None: the question doesn't ask to answer a paper's questions. []: all of them. Else the numbers asked for."""
    question = _without_typos(question)
    if not _PAPER_TASK.search(question):
        return None
    numbers: list[int] = []
    first = _FIRST_OR_LAST.search(question)
    if first and first.group(1).lower() == "first":
        return list(range(1, min(int(first.group(2)), 200) + 1))
    for found in _ASKED_NUMBERS.finditer(question):
        for first, last in re.findall(r"(\d{1,3})(?:\s*(?:-|–|to|through)\s*(\d{1,3}))?", found.group(1)):
            a, b = int(first), int(last or first)
            numbers.extend(range(a, min(b, a + 200) + 1) if b >= a else [a])
    return list(dict.fromkeys(numbers))


def last_questions(question: str) -> int:
    """For "answer the last 5 questions": 5. Otherwise 0."""
    found = _FIRST_OR_LAST.search(question)
    return int(found.group(2)) if found and found.group(1).lower() == "last" else 0


def paper_questions(text: str) -> list[PaperQuestion]:
    """The numbered questions of a test or worksheet, in order. Empty if the text isn't one: numbered clauses of
    a contract or policy are not questions."""
    starts = [(m.start(), int(m.group(1)), m.end()) for m in _ITEM_START.finditer(text)]
    best: list[tuple[int, int, int]] = []
    for i, first in enumerate(starts):
        chain = [first]
        for item in starts[i + 1:]:
            if item[1] == chain[-1][1] + 1:
                chain.append(item)
        if len(chain) >= len(best):   # on a tie the later one: a paper's numbered instructions come before it
            best = chain
    directions = [(int(m.group(1)), int(m.group(2)), m.start()) for m in _DIRECTIONS.finditer(text)]
    found = []
    for i, (start, number, body) in enumerate(best):
        end = best[i + 1][0] if i + 1 < len(best) else len(text)
        chunk = text[body:end]
        cut = _DIRECTIONS.search(chunk)
        if cut:
            chunk = chunk[:cut.start()]
        chunk = _HEADING_TAIL.sub("", chunk.strip())
        applies = [d for d in directions if d[0] <= number <= d[1] and d[2] < start]
        note = ""
        if applies:
            at = applies[-1][2]
            note = _ITEM_START.split(text[at:start], maxsplit=1)[0].strip()
        options_at = chunk.find("(A)")
        options = {m.group(1): " ".join(m.group(2).split()) for m in _OPTION.finditer(chunk[options_at:])} \
            if options_at >= 0 else {}
        found.append(PaperQuestion(number, chunk, note, start, options))
    asks = sum(bool(q.options) or "?" in q.text or "___" in q.text for q in found)
    if len(found) < 3 or asks < len(found) / 2:
        return []
    return found


PAPER_WORDS = {"answer", "answers", "solve", "attempt", "complete", "question", "questions", "problem", "problems",
               "all", "every", "document", "file", "doc", "pdf", "paper", "test", "please"}

SOLVE_SYSTEM = "You are a careful test-taker. You work through each question step by step and check your arithmetic."


def solve_prompt(item: PaperQuestion) -> str:
    directions = f"{item.directions}\n\n" if item.directions else ""
    last = ('End with a last line of the form "Answer: (X)", where X is the letter of the single best option.'
            if item.options else 'End with a last line of the form "Answer: " followed by a short answer.')
    return (f"Answer this question from a test.\n\n{directions}Question {item.number}:\n{item.text}\n\n"
            "Work it out in a few short steps, using only what the question gives you. For a calculation, show "
            f"each step and check it. {last}")


def read_choice(answer: str, item: PaperQuestion) -> str | None:
    """The letter the model chose, if it gave exactly one valid option on its "Answer:" line."""
    if not item.options:
        lines = [line for line in answer.strip().splitlines() if line.strip()]
        final = re.sub(r"^\W*answer\W*", "", lines[-1], flags=re.I).strip(" *") if lines else ""
        return final or None
    choices = _CHOICE.findall(answer)
    return choices[-1].upper() if choices and choices[-1].upper() in item.options else None
