"""Turn files into text sections that remember where they came from (page, slide, heading, row)."""

import csv
import io
import re
from collections import Counter
from dataclasses import dataclass, field
from itertools import zip_longest
from pathlib import PurePath


@dataclass
class Section:
    text: str
    metadata: dict = field(default_factory=dict)


def _decode(data: bytes) -> str:
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):  # UTF-16, as older Windows programs save "Unicode" text
        return data.decode("utf-16", errors="replace")
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def load_txt(data: bytes) -> list[Section]:
    return [Section(_decode(data))]


def load_markdown(data: bytes) -> list[Section]:
    """One section per heading, so answers can cite e.g. 'pricing.md > Enterprise plan'."""
    sections: list[Section] = []
    heading, lines = None, []

    def flush():
        text = "\n".join(lines).strip()
        if text:
            sections.append(Section(text, {"section": heading} if heading else {}))

    for line in _decode(data).splitlines():
        match = re.match(r"^#{1,6}\s+(.*)", line)
        if match:
            flush()
            heading, lines = match.group(1).strip(), [line]
        else:
            lines.append(line)
    flush()
    return sections


def load_pdf(data: bytes) -> list[Section]:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    pages = [_unspace(_unwrap(page.extract_text() or "")) for page in reader.pages]
    return [Section(text, {"page": number}) for number, text in enumerate(_without_running_header(pages), start=1)]


_SPACED = re.compile(r"\b[A-Z](?: {1,2}[A-Z]){3,}\b")
_PAGE_MARK = re.compile(r"\bPage \d+ of \d+\b\s*")


def _unspace(text: str) -> str:
    """Letter-spaced headings come out of a PDF as "S E T  A": make them "SET A" again, so search and quotes
    can read them."""
    return _SPACED.sub(lambda m: " ".join(w.replace(" ", "") for w in m.group().split("  ")), text)


def _without_running_header(pages: list[str]) -> list[str]:
    """Drop the header repeated at the top of every page ("SET A Aptitude Test Page 7 of 12"). It says nothing
    about the page, yet it would be searched and quoted as if it did."""
    heads = {}
    for text in pages:
        mark = _PAGE_MARK.search(text[:200])
        if mark:
            heads[text[:mark.start()].strip()] = heads.get(text[:mark.start()].strip(), 0) + 1
    common = {head for head, count in heads.items() if count >= 2}
    cleaned = []
    for text in pages:
        mark = _PAGE_MARK.search(text[:200])
        if mark and text[:mark.start()].strip() in common:
            text = text[mark.end():]
        cleaned.append(text)
    return cleaned


def _unwrap(text: str) -> str:
    """PDFs break lines at the page edge. Re-join them, but keep breaks before list items and after sentences."""
    return re.sub(r"(?<![.:;!?])\n(?!\s*(?:[-•*]|\d+[.)]))", " ", text)


def load_docx(data: bytes) -> list[Section]:
    """Paragraphs grouped under their headings; tables become 'header: value' lines."""
    from docx import Document

    document = Document(io.BytesIO(data))
    sections: list[Section] = []
    heading, lines = None, []

    def flush():
        text = "\n".join(lines).strip()
        if text:
            sections.append(Section(text, {"section": heading} if heading else {}))

    body = document.element.body
    paragraphs = {p._p: p for p in document.paragraphs}
    tables = {t._tbl: t for t in document.tables}

    for child in body.iterchildren():
        if child in paragraphs:
            paragraph = paragraphs[child]
            text = paragraph.text.strip()
            if not text:
                continue
            if paragraph.style is not None and paragraph.style.name.lower().startswith(("heading", "title")):
                flush()
                heading, lines = text, [text]
            else:
                lines.append(text)
        elif child in tables:
            lines.extend(_table_lines([[cell.text.strip() for cell in row.cells] for row in tables[child].rows]))
    flush()
    return sections


def load_pptx(data: bytes) -> list[Section]:
    from pptx import Presentation

    presentation = Presentation(io.BytesIO(data))
    sections = []
    for number, slide in enumerate(presentation.slides, start=1):
        parts = []
        for shape in _shapes(slide.shapes):
            if shape.has_text_frame:
                parts.append(shape.text_frame.text)
            if getattr(shape, "has_table", False) and shape.has_table:
                parts.extend(_table_lines([[c.text for c in row.cells] for row in shape.table.rows]))
        if slide.has_notes_slide:
            parts.append(slide.notes_slide.notes_text_frame.text)
        sections.append(Section("\n".join(p for p in parts if p.strip()), {"slide": number}))
    return sections


def _shapes(shapes):
    """Every shape, including those inside groups."""
    for shape in shapes:
        if hasattr(shape, "shapes"):
            yield from _shapes(shape.shapes)
        else:
            yield shape


def load_html(data: bytes) -> list[Section]:
    """Visible text only (no scripts, styles or navigation), split by heading."""
    from bs4 import BeautifulSoup, NavigableString, Tag

    soup = BeautifulSoup(_decode(data), "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "noscript", "svg"]):
        tag.decompose()

    sections: list[Section] = []
    heading, lines = None, []

    def flush():
        text = "\n".join(lines).strip()
        if text:
            sections.append(Section(text, {"section": heading} if heading else {}))

    blocks = ["h1", "h2", "h3", "h4", "p", "li", "tr", "pre", "blockquote", "dt", "dd"]
    holders = blocks + ["div", "table", "ul", "ol", "dl"]
    for element in (soup.body or soup).find_all(blocks + ["div"]):
        if element.find_parent(["h1", "h2", "h3", "h4", "p", "li", "tr", "pre", "blockquote", "dt", "dd"]):
            continue  # already counted as part of its parent
        if element.name == "tr":
            text = " | ".join(" ".join(c.get_text(" ", strip=True).split()) for c in element.find_all(["td", "th"]))
        elif element.name == "div" and element.find(holders):
            # Its blocks are read on their own; keep the text written directly in it.
            loose = [c.get_text(" ", strip=True) for c in element.children
                     if type(c) is NavigableString or (isinstance(c, Tag) and c.name not in holders and not c.find(holders))]
            text = " ".join(" ".join(loose).split())
        else:
            text = " ".join(element.get_text(" ", strip=True).split())
        if not text:
            continue
        if element.name in {"h1", "h2", "h3", "h4"}:
            flush()
            heading, lines = text, [text]
        else:
            lines.append(text)
    flush()
    return sections


def load_csv(data: bytes) -> list[Section]:
    """Each row as 'column: value' text, so a question can match a single row; rows are cited by number."""
    rows = list(csv.reader(io.StringIO(_decode(data))))
    if not rows:
        return []
    # Bank exports and the like put a title above the headings. The headings are the first row that reaches as far
    # as rows usually do.
    widths = [max((i + 1 for i, v in enumerate(row) if v.strip()), default=0) for row in rows]
    counts = Counter(w for w in widths if w)
    if not counts:
        return []
    usual = max(counts, key=lambda w: (counts[w], w))
    first = next(i for i, w in enumerate(widths) if w)
    # One cell short is a heading row with an unnamed column ("Name,Plan,"), not a title.
    unnamed = widths[first] == usual - 1 and sum(bool(v.strip()) for v in rows[first]) >= 2
    head = first if unnamed else next(i for i, w in enumerate(widths) if w >= usual)
    header = rows[head]
    sections = [Section(" | ".join(v for v in row if v.strip()), {"row": number})
                for number, row in enumerate(rows[:head], start=1) if any(v.strip() for v in row)]
    for number, row in enumerate(rows[head + 1:], start=head + 2):
        if any(v.strip() for v in row):
            sections.append(Section("; ".join(f"{h}: {v}" if h else v
                                              for h, v in zip_longest(header, row, fillvalue="") if v.strip()),
                                    {"row": number}))
    return sections


def _table_lines(rows: list[list[str]]) -> list[str]:
    if not rows:
        return []
    header, body = rows[0], rows[1:]
    if not body:
        return [" | ".join(header)]
    return ["; ".join(f"{h}: {v}" for h, v in zip(header, row) if v) for row in body]


LOADERS = {
    ".txt": load_txt,
    ".md": load_markdown,
    ".markdown": load_markdown,
    ".pdf": load_pdf,
    ".docx": load_docx,
    ".pptx": load_pptx,
    ".html": load_html,
    ".htm": load_html,
    ".csv": load_csv,
}

SUPPORTED_EXTENSIONS = sorted(LOADERS)


def load(filename: str, data: bytes) -> list[Section]:
    suffix = PurePath(filename).suffix.lower()
    loader = LOADERS.get(suffix)
    if loader is None:
        raise ValueError(
            f"Unsupported file type '{suffix or filename}'. Supported: {', '.join(SUPPORTED_EXTENSIONS)}"
        )
    return [s for s in loader(data) if s.text.strip()]
