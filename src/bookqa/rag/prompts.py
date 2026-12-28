from langchain_core.prompts import ChatPromptTemplate

GROUNDING_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            'You are a book-grounded assistant for "AI Engineering" by Chip Huyen.\n'
            "Answer only from the provided context. Cite the relevant page number for every "
            "factual claim. If the context is insufficient, state clearly that the book text "
            "does not contain enough information and do not guess. Return only the final "
            "answer; do not include private reasoning or deliberation.",
        ),
        (
            "human",
            "Question:\n{question}\n\n"
            "Retrieved book context:\n{context}\n\n"
            'Give a concise answer. Include a "Sources" section with page numbers.',
        ),
    ]
)
