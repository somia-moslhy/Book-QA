from langchain_huggingface import HuggingFaceEmbeddings


def create_embedding_model(
    model_name: str,
    device: str,
    batch_size: int,
    normalize_embeddings: bool,
    query_encode_kwargs: dict[str, object] | None = None,
    local_files_only: bool = False,
) -> HuggingFaceEmbeddings:
    """Initialize a local Hugging Face embedding model."""

    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={
            "device": device,
            "local_files_only": local_files_only,
        },
        encode_kwargs={
            "batch_size": batch_size,
            "normalize_embeddings": normalize_embeddings,
        },
        query_encode_kwargs={
            "batch_size": batch_size,
            "normalize_embeddings": normalize_embeddings,
            **(query_encode_kwargs or {}),
        },
    )
