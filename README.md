# Book-QA

Book-QA is a grounded question-answering application for *AI Engineering* by Chip Huyen.
It combines native PDF text extraction, LangChain chunking, Hugging Face embeddings,
Chroma vector search, BM25 lexical search, reciprocal-rank fusion, and a configurable
LangChain chat model.

## Architecture

- `src/bookqa/ingestion`: PyMuPDF native text extraction and page rendering
- `src/bookqa/preprocessing`: NumPy/OpenCV image preprocessing
- `src/bookqa/indexing`: recursive chunking, embeddings, and Chroma indexing
- `src/bookqa/retrieval`: cosine semantic retrieval and hybrid BM25/semantic retrieval
- `src/bookqa/rag`: context construction, grounding prompts, LLM providers, and pipeline
- `scripts/`: extraction, indexing, search, and question-answering commands
- `configs/`: embedding, index, and RAG configuration
- `tests/`: focused unit tests

## Installation

```powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
pip install -e ".[dev]"
```

## Build the Existing Index

The repository already contains generated chunks and a local Chroma store. Rebuild only
when source text or configuration has changed:

```powershell
python scripts/extract_text.py
python scripts/chunk_book.py
python scripts/build_index.py
```

## Ask a Question

Set an API key only when using the paid OpenAI provider:

```powershell
$env:OPENAI_API_KEY="..."
python scripts/ask_book.py "What is the difference between RAG and fine-tuning?"
```

The answer script uses hybrid retrieval and refuses to invent an answer when retrieved
passages are insufficient. Override the model with:

```powershell
python scripts/ask_book.py "What is RAG?" --model gpt-4o-mini
```

## Tests and Lint

```powershell
pytest
ruff check .
ruff format --check .
```
