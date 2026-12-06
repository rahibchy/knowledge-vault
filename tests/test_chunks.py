from document_loader import Section
from vector_store import build_chunks


def test_every_chunk_keeps_its_document_and_page():
    long_text = "Annual leave is 20 days. " * 60          # long enough to be split into several chunks
    chunks = build_chunks([Section(long_text, {"page": 3}), Section("Short note.", {"page": 4})], "doc1", "handbook.pdf")

    assert len(chunks) > 2
    assert all(c.metadata["document_id"] == "doc1" and c.metadata["source"] == "handbook.pdf" for c in chunks)
    assert {c.metadata["page"] for c in chunks} == {3, 4}
    assert all(len(c.page_content) <= 500 for c in chunks)


def test_empty_sections_are_dropped():
    assert build_chunks([Section("   "), Section("")], "doc1", "blank.pdf") == []
