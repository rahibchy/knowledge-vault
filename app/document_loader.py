from pathlib import Path


def load_text_file(file_path: Path) -> str:
    return file_path.read_text(encoding="utf-8")

from pypdf import PdfReader


def load_pdf_file(file_path: Path) -> str:
    reader = PdfReader(file_path)

    text = ""

    for page in reader.pages:
        text += page.extract_text() or ""

    return text

def load_document(file_path: Path) -> str:
    suffix = file_path.suffix.lower()

    if suffix == ".txt":
        return load_text_file(file_path)

    elif suffix == ".pdf":
        return load_pdf_file(file_path)

    else:
        raise ValueError(
            f"Unsupported file type: {suffix}"
        )