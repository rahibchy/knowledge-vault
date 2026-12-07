import io
from pathlib import Path

import pytest

from knowledge_vault import loaders
from knowledge_vault.store import build_chunks, location

SAMPLES = Path(__file__).resolve().parent.parent / "samples" / "work"
HOME = SAMPLES.parent / "home"


def sample(name):
    return loaders.load(name, (SAMPLES / name).read_bytes())


def test_every_sample_loads_with_text():
    files = [p for p in SAMPLES.iterdir() if p.suffix in loaders.LOADERS]
    assert {p.suffix for p in files} >= {".md", ".txt", ".pdf", ".docx", ".pptx", ".html", ".csv"}
    for path in files + [p for p in HOME.iterdir() if p.suffix in loaders.LOADERS]:
        assert sum(len(s.text) for s in loaders.load(path.name, path.read_bytes())) > 300, path.name


def test_pdf_keeps_page_numbers_and_rejoins_wrapped_lines():
    sections = sample("service-level-agreement.pdf")
    assert [s.metadata["page"] for s in sections] == [1, 2, 3]
    credits = sections[1].text
    assert "receives a credit on the monthly fee" in credits      # line wrap removed
    assert "\n- Uptime below 95.0%: 50% credit." in credits       # list items kept on their own lines


def test_docx_groups_by_heading_and_reads_tables():
    sections = {s.metadata.get("section"): s.text for s in sample("sales-playbook.docx")}
    assert "Who can approve: VP of Sales" in sections["Discount approval"]


def test_pptx_cites_slides():
    sections = sample("q3-business-review.pptx")
    assert sections[1].metadata == {"slide": 2}
    assert "112%" in sections[1].text


def test_html_drops_scripts_navigation_and_footer_and_keeps_table_rows():
    text = "\n".join(s.text for s in sample("security-and-compliance.html"))
    assert "analytics would load" not in text
    assert "Trust Center" not in text.split("Security and Compliance", 1)[0]
    assert "Contact security@" not in text
    assert "Postmark | Sending email notifications | US" in text


def test_markdown_sections_follow_headings():
    sections = loaders.load("notes.md", b"intro\n# Alpha\none\n## Beta\ntwo")
    assert [s.metadata.get("section") for s in sections] == [None, "Alpha", "Beta"]


def test_csv_rows_become_labelled_text():
    sections = loaders.load("t.csv", b"Name,Plan\nSlack,All plans\n,\nOkta,Enterprise only\n")
    assert [s.text for s in sections] == ["Name: Slack; Plan: All plans", "Name: Okta; Plan: Enterprise only"]
    assert [location(s.metadata) for s in sections] == ["row 2", "row 4"]


def test_windows_encoded_text_is_read():
    assert loaders.load("old.txt", "café – 20 days".encode("cp1252"))[0].text == "café – 20 days"


def test_unsupported_type_lists_what_is_supported():
    with pytest.raises(ValueError, match="Supported: .csv"):
        loaders.load("image.png", b"\x89PNG")


def test_chunks_carry_document_file_and_location():
    long_text = "Annual leave is 20 days. " * 80
    chunks = build_chunks([loaders.Section(long_text, {"page": 3})], "doc1", "handbook.pdf")
    assert len(chunks) > 2
    assert all(c.metadata == {"document_id": "doc1", "source": "handbook.pdf", "page": 3} for c in chunks)
    assert len({c.id for c in chunks}) == len(chunks)


def test_docx_built_in_memory():
    from docx import Document

    document = Document()
    document.add_heading("Leave", level=1)
    document.add_paragraph("Staff get 20 days.")
    buffer = io.BytesIO()
    document.save(buffer)

    assert loaders.load("x.docx", buffer.getvalue())[0].metadata == {"section": "Leave"}
