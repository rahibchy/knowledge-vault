"""Dates pulled out of documents while they are indexed: no language model, so it is instant even for thousands of files.

Each date keeps the sentence it appeared in, so the app can show "Policy renews on 14 January 2027" with its source.
"""

import re
from datetime import date

from .loaders import Section
from .storage import Fact

MONTHS = {name: number for number, names in enumerate([
    ("january", "jan"), ("february", "feb"), ("march", "mar"), ("april", "apr"), ("may",), ("june", "jun"),
    ("july", "jul"), ("august", "aug"), ("september", "sep", "sept"), ("october", "oct"), ("november", "nov"),
    ("december", "dec"),
], start=1) for name in names}

_MONTH = r"(january|february|march|april|may|june|july|august|september|october|november|december|jan|feb|mar|apr|jun|jul|aug|sept?|oct|nov|dec)\.?"
_PATTERNS = [
    # 14 January 2027, 14 Jan. 2027, 14th of January 2027
    (re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?(?:\s+of)?\s+{_MONTH},?\s+(\d{{4}})\b", re.I), ("d", "m", "y")),
    # January 14, 2027 / Jan 14 2027
    (re.compile(rf"\b{_MONTH}\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b", re.I), ("m", "d", "y")),
    # 2027-01-14
    (re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b"), ("y", "m", "d")),
    # 14/01/2027 or 01/14/2027. Only where one part is over 12: 03/04/2027 could be either, so it is left out.
    (re.compile(r"(?<![\d/.])(1[3-9]|2\d|3[01])([/.])(0?[1-9]|1[0-2])\2(\d{4})(?![\d/])"), ("d", "", "m", "y")),
    (re.compile(r"(?<![\d/.])(0?[1-9]|1[0-2])([/.])(1[3-9]|2\d|3[01])\2(\d{4})(?![\d/])"), ("m", "", "d", "y")),
]


def _sentence_around(text: str, start: int, end: int, limit: int = 220) -> str:
    left = max(text.rfind(". ", 0, start), text.rfind("\n", 0, start))
    right_candidates = [i for i in (text.find(". ", end), text.find("\n", end)) if i != -1]
    right = min(right_candidates) + 1 if right_candidates else len(text)
    sentence = " ".join(text[left + 1:right].split())
    if len(sentence) > limit:  # keep the date in view
        middle = sentence.find(text[start:end].split()[0])
        lo = max(0, middle - limit // 2)
        sentence = ("..." if lo else "") + sentence[lo:lo + limit].strip() + "..."
    return sentence


def find_dates(text: str) -> list[tuple[date, str]]:
    found = []
    for pattern, order in _PATTERNS:
        for match in pattern.finditer(text):
            parts = dict(zip(order, match.groups()))
            month = parts["m"]
            month = MONTHS.get(month.lower().rstrip(".")) if not month.isdigit() else int(month)
            try:
                value = date(int(parts["y"]), month, int(parts["d"]))
            except (TypeError, ValueError):
                continue
            if 1990 <= value.year <= 2100:
                found.append((value, _sentence_around(text, match.start(), match.end())))
    return found


def extract(sections: list[Section], source: str, location_of) -> list[Fact]:
    facts, seen = [], set()
    for section in sections:
        for value, sentence in find_dates(section.text):
            key = (value, sentence)
            if key not in seen:
                seen.add(key)
                facts.append(Fact("date", value.isoformat(), sentence, source, location_of(section.metadata)))
    return facts
