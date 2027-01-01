from langchain_text_splitters import RecursiveCharacterTextSplitter


def recursive_chunk_text(
    text: str,
    chunk_size: int = 1000,
    overlap: int = 150,
) -> list[str]:
    """Split text using LangChain's recursive text splitter."""

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", ". ", "? ", "! ", "\n", " ", ""],
        length_function=len,
        keep_separator="end",
    )

    return splitter.split_text(text)


def chunk_pages_recursive(
    pages: list[dict[str, str | int]],
    chunk_size: int = 1000,
    overlap: int = 150,
) -> list[dict[str, str | int]]:
    """Split book pages while preserving source metadata."""

    all_chunks = []

    for page in pages:
        page_number = int(page["page_number"])
        text = str(page["text"])

        chunks = recursive_chunk_text(
            text,
            chunk_size=chunk_size,
            overlap=overlap,
        )

        for index, chunk in enumerate(chunks, start=1):
            all_chunks.append(
                {
                    "chunk_id": f"page_{page_number:04d}_chunk_{index:03d}",
                    "parent_id": f"page_{page_number:04d}",
                    "page_number": page_number,
                    "text": chunk,
                }
            )

    return all_chunks
