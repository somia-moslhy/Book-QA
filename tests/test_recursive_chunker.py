from bookqa.indexing.recursive_chunker import (
    chunk_pages_recursive,
    recursive_chunk_text,
)


def test_empty_text_returns_no_chunks():
    assert recursive_chunk_text("") == []


def test_chunks_respect_size_limit():
    text = "Machine learning is useful. " * 50

    chunks = recursive_chunk_text(
        text,
        chunk_size=100,
        overlap=10,
    )

    assert len(chunks) > 1
    assert all(len(chunk) <= 100 for chunk in chunks)


def test_chunks_preserve_page_metadata():
    pages = [{"page_number": 5, "text": "Machine learning is useful."}]

    chunks = chunk_pages_recursive(pages)

    assert len(chunks) == 1
    assert chunks[0]["page_number"] == 5
    assert chunks[0]["parent_id"] == "page_0005"
    assert chunks[0]["chunk_id"] == "page_0005_chunk_001"
