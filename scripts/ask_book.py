import argparse
import json
from pathlib import Path

import yaml

from bookqa.indexing.embedder import create_embedding_model
from bookqa.indexing.vector_store import create_vector_store
from bookqa.rag.llm import create_chat_model
from bookqa.rag.pipeline import BookQAPipeline
from bookqa.retrieval.hybrid import HybridRetriever


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ask grounded questions about AI Engineering.",
    )
    parser.add_argument("question", nargs="?", help="Question to answer")
    parser.add_argument(
        "--provider",
        choices=["ollama", "openai"],
        help="Override the configured LLM provider",
    )
    parser.add_argument("--model", help="Override the configured model name")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parents[1]

    embedding_config = yaml.safe_load(
        (project_root / "configs/embedding.yaml").read_text(encoding="utf-8")
    )
    index_config = yaml.safe_load((project_root / "configs/index.yaml").read_text(encoding="utf-8"))
    rag_config = yaml.safe_load((project_root / "configs/rag.yaml").read_text(encoding="utf-8"))

    embedding_model = create_embedding_model(**embedding_config)
    vector_store = create_vector_store(
        embedding_model=embedding_model,
        persist_directory=project_root / index_config["persist_directory"],
        collection_name=index_config["collection_name"],
    )

    chunks_path = project_root / index_config["chunks_path"]
    chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
    retriever = HybridRetriever(
        vector_store,
        chunks,
        semantic_k=int(rag_config["semantic_k"]),
        bm25_k=int(rag_config["bm25_k"]),
    )

    provider = args.provider or str(rag_config["provider"])
    model = args.model or str(rag_config["model"])
    chat_model = create_chat_model(
        provider=provider,
        model=model,
        temperature=float(rag_config["temperature"]),
        base_url=rag_config.get("base_url"),
    )
    pipeline = BookQAPipeline(
        retriever=retriever,
        chat_model=chat_model,
        max_context_characters=int(rag_config["max_context_characters"]),
        minimum_retrieval_results=int(rag_config["minimum_retrieval_results"]),
        min_semantic_relevance=float(rag_config["min_semantic_relevance"]),
        min_bm25_query_coverage=float(rag_config["min_bm25_query_coverage"]),
    )

    question = args.question
    if question is None:
        question = input("Enter your question: ").strip()
    if not question:
        raise ValueError("Question cannot be empty")

    result = pipeline.answer(question)
    print(f"\nAnswer:\n{result.answer}")

    if result.sources:
        pages = ", ".join(str(source["page_number"]) for source in result.sources)
        print(f"\nSources: pages {pages}")


if __name__ == "__main__":
    main()
