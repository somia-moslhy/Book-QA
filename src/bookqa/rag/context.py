from bookqa.retrieval.hybrid import RetrievalResult


def build_context(
    results: list[RetrievalResult],
    max_characters: int = 8_000,
) -> tuple[str, list[dict[str, str | int]]]:
    """Build a bounded, deduplicated context and its source metadata."""
    parts: list[str] = []
    sources: list[dict[str, str | int]] = []
    seen_chunk_ids: set[str] = set()
    character_count = 0

    for result in results:
        document = result.document
        chunk_id = str(document.metadata["chunk_id"])
        page_number = int(document.metadata["page_number"])
        if chunk_id in seen_chunk_ids:
            continue

        section = f"[Source: page {page_number}, chunk {chunk_id}]\n{document.page_content.strip()}"
        if character_count + len(section) > max_characters:
            remaining = max_characters - character_count
            if remaining < 300:
                break
            section = section[:remaining].rstrip()

        parts.append(section)
        character_count += len(section)
        seen_chunk_ids.add(chunk_id)
        sources.append(
            {
                "page_number": page_number,
                "chunk_id": chunk_id,
            }
        )

        if character_count >= max_characters:
            break

    context = "\n\n".join(parts)
    sources.sort(key=lambda source: int(source["page_number"]))
    return context, sources
