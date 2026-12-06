from dataclasses import dataclass, field
from pathlib import Path

from pypdf import PdfReader


@dataclass
class Section:
    """A piece of a document plus where it came from (e.g. its PDF page number)."""
    text: str
    metadata: dict = field(default_factory=dict)


def load_text_file(file_path: Path) -> list[Section]:
    return [Section(file_path.read_text(encoding="utf-8"))]


def load_pdf_file(file_path: Path) -> list[Section]:
    """One section per page, so answers can cite the page they came from."""
    reader = PdfReader(file_path)

    return [
        Section(page.extract_text() or "", {"page": number})
        for number, page in enumerate(reader.pages, start=1)
    ]


def load_document(file_path: Path) -> list[Section]:
    suffix = file_path.suffix.lower()

    if suffix == ".txt":
        return load_text_file(file_path)

    elif suffix == ".pdf":
        return load_pdf_file(file_path)

    else:
        raise ValueError(
            f"Unsupported file type: {suffix}"
        )


def full_text(sections: list[Section]) -> str:
    return "\n\n".join(section.text for section in sections)
