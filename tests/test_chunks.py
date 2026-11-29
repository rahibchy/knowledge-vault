from vector_store import build_chunks


def test_every_chunk_keeps_its_source_document():
    long_text = "Annual leave is 20 days. " * 60          # long enough to be split into several chunks
    chunks = build_chunks([long_text, "Short note."], ["handbook.txt", "note.txt"])

    assert len(chunks) > 2
    assert {c.metadata["source"] for c in chunks} == {"handbook.txt", "note.txt"}
    assert all(len(c.page_content) <= 500 for c in chunks)
