# BookQA: Intelligent Book Question Answering System

## Project Overview

BookQA is a local question-answering application for Chip Huyen's *AI Engineering:
Building Applications with Foundation Models*. It retrieves relevant passages from the
book's indexed native PDF text and supplies them to a language model before answer
generation.

Large technical books are difficult to search with ordinary keyword lookup alone. A
Retrieval-Augmented Generation (RAG) system combines retrieval with generation: it first
finds potentially relevant source passages and then asks a language model to answer using
those passages. This gives the answer a book-specific context and allows the application to
display source-page references. Grounding reduces reliance on the model's general memory,
but does not guarantee factual correctness.

## Problem Statement

Manually searching a long PDF is time-consuming. Relevant information may use terminology
that differs from the question, and an answer may depend on material spread across multiple
pages. Conversely, a general-purpose LLM without book context can produce plausible
answers that are absent from or inconsistent with the source.

BookQA addresses these problems with semantic and lexical retrieval over extracted book
text, followed by a constrained answer-generation step with page-aware context.

## Project Objectives

- Answer questions using the indexed content of the specified book.
- Retrieve relevant passages through semantic and lexical methods.
- Generate context-aware responses with a locally hosted language model.
- Preserve page-level metadata and present source references.
- Make retrieval details inspectable so users can see how passages were selected.

## Key Features

Implemented functionality:

- Native PDF text extraction with page numbers using PyMuPDF.
- Page-aware recursive chunking with LangChain's
  `RecursiveCharacterTextSplitter`.
- Local embeddings using `BAAI/bge-small-en-v1.5`.
- Persistent vector storage in ChromaDB with cosine distance.
- Hybrid retrieval combining Chroma semantic search and local BM25.
- Reciprocal Rank Fusion (RRF) to combine the two result rankings.
- Separate semantic distance, semantic relevance, BM25, and RRF scores.
- Bounded context construction with chunk and page metadata.
- Grounded answer generation with Ollama and `qwen3.5:2b`.
- Streamlit chat interface with session history, sample questions, index status,
  retrieval details, page-number citation matching, and rendered PDF source pages.
- Separate runtime health states for Ollama, the configured model, embeddings, Chroma,
  the RAG pipeline, and the source PDF.
- Clear chat removes conversation and page selections without unloading local resources;
  reloading services preserves chat and reuses the persistent index.
- Answer-generation time and a compact list of unique physical PDF pages cited.
- Command-line interfaces for search and question answering.

The current Streamlit citation check matches page numbers written in the answer against
pages included in the model context. It does not verify that a cited page factually
supports each claim.

## System Architecture

```mermaid
flowchart TD
    PDF["Local book PDF"] --> EXTRACT["PyMuPDF native text extraction"]
    EXTRACT --> PAGES["Page text + page_number"]
    PAGES --> CHUNK["RecursiveCharacterTextSplitter"]
    CHUNK --> CHUNKS["Chunks with chunk_id, parent_id, page_number"]
    CHUNKS --> EMBED["HuggingFace BGE embeddings"]
    EMBED --> CHROMA["Persistent Chroma collection"]

    USER["Question"] --> UI["Streamlit UI or CLI"]
    UI --> PIPE["BookQAPipeline"]
    PIPE --> HYBRID["HybridRetriever"]
    HYBRID --> SEM["Chroma semantic search"]
    HYBRID --> BM25["Local BM25 over chunks"]
    SEM --> RRF["Reciprocal Rank Fusion"]
    BM25 --> RRF
    RRF --> FILTER["Semantic relevance / BM25 coverage filtering"]
    FILTER --> CONTEXT["Bounded context + source metadata"]
    CONTEXT --> PROMPT["Grounding prompt"]
    PROMPT --> LLM["Ollama ChatOllama: qwen3.5:2b"]
    LLM --> ANSWER["Answer + retrieved source metadata"]
    ANSWER --> AUDIT["Streamlit page-number citation matching"]
    AUDIT --> UI

    PDF --> RENDER["PyMuPDF page renderer"]
    RENDER --> PAGEIMAGE["Source page image"]
    PAGEIMAGE --> UI["Streamlit UI"]
```

Page rendering is used to display PDF pages in the UI. It is separate from the text
retrieval path: embedded images and diagram content are not currently indexed.

## Technology Stack

| Technology | Role |
|---|---|
| Python 3.12 | Application and pipeline implementation |
| PyMuPDF (`pymupdf`) | Native PDF text extraction and RGB page rendering |
| NumPy | Represents rendered page pixels as RGB arrays |
| Pillow (`PIL`) | Saves rendered page arrays in the DPI experiment script |
| LangChain Core | Prompt templates, documents, and chat-model interface |
| LangChain Text Splitters | Recursive, page-local text chunking |
| `langchain-huggingface` / Sentence Transformers | Local BGE document and query embeddings |
| ChromaDB / `langchain-chroma` | Persistent vector index and cosine-distance retrieval |
| Local BM25 implementation | Lexical ranking over loaded text chunks |
| Reciprocal Rank Fusion | Combines semantic and BM25 result ranks |
| Ollama / `langchain-ollama` | Local chat model integration |
| Streamlit | Chat interface and source/retrieval presentation |
| FastAPI / Uvicorn | Authenticated HTTP API and ASGI server |
| Pydantic | API request and response validation |
| Pytest | Unit tests for ingestion, retrieval, pipeline, UI service, and API |
| Ruff | Linting and formatting |

OpenCV is not used or declared as a project dependency in the current implementation.

## Project Structure

```text
.
├── app.py                         # Streamlit entry point
├── configs/
│   ├── embedding.yaml              # Embedding model/device/encoding options
│   ├── index.yaml                  # Chroma collection and local data paths
│   ├── rag.yaml                    # LLM and retrieval/context settings
│   └── default.yaml                # Currently empty; not consumed by the app
├── data/                           # Local PDF, extracted text, chunks, vector index
├── .env.example                    # Documented API environment variables; not loaded automatically
├── docs/
│   ├── architecture.md             # Currently empty
│   ├── decisions/0001-ocr-engine.md # Decision record stub; OCR is not implemented
│   ├── steps/01-pdf-to-image.md    # Page-rendering DPI experiment notes
│   └── TECHNICAL_DOCUMENTATION.md  # Detailed Arabic developer documentation
├── scripts/
│   ├── extract_text.py             # Extract text and page metadata
│   ├── chunk_book.py               # Create the chunk JSON file
│   ├── build_index.py              # Embed chunks and populate Chroma
│   ├── search_book.py              # Inspect hybrid retrieval results
│   ├── ask_book.py                 # Command-line RAG interface
│   └── image_experiment.py         # Render/save sample pages at multiple DPIs
├── src/bookqa/
│   ├── config.py                   # Currently empty; YAML is loaded by app/service scripts
│   ├── ingestion/                  # PDF text extraction and page rendering
│   ├── indexing/                   # Chunking, embeddings, and Chroma setup
│   ├── retrieval/                  # Semantic search and hybrid BM25/RRF
│   ├── rag/                        # Context, prompt, LLM factory, and pipeline
│   ├── ui/                         # UI-facing answer preparation and resource loading
│   └── api/                        # FastAPI routes, schemas, auth, settings, and startup
└── tests/                          # Focused unit tests
```

The local corpus is excluded from Git. In the inspected local snapshot it contains a
535-page PDF, extracted text for 529 non-empty pages, 1,514 chunks, and 1,514 Chroma
documents. The vector collection reports `hnsw:space=cosine`; the stored embedding
dimension is 384. These are local-index statistics and may differ after re-indexing.

## Installation and Setup

The project declares Python `>=3.12,<3.13`. Activate the existing Conda environment and
install the project and development tools:

```powershell
conda activate ai_env
python --version
python -m pip install -e ".[dev]"
```

The local model must be available through Ollama. If it is not installed, download it
locally and start or open the Ollama service:

```powershell
ollama pull qwen3.5:2b
ollama serve
```

The application settings are in:

- `configs/embedding.yaml`: `BAAI/bge-small-en-v1.5`, configured device, batch size,
  normalization, and query encoding options.
- `configs/index.yaml`: Chroma collection name and paths to chunks and vector storage.
- `configs/rag.yaml`: provider, model, temperature, retrieval limits, context size,
  and relevance thresholds.

The Streamlit application is configured for local Ollama only. The CLI's optional OpenAI
provider requires the `openai` extra and `OPENAI_API_KEY`; it is not used by the Streamlit
application.

The PDF and generated index files must be present locally at the paths configured or
expected by the scripts, including `data/raw/ai_engineering.pdf`. Do not rebuild an
existing index unless the source text or indexing configuration has changed.

## How to Run

Launch the Streamlit application:

```powershell
python -m streamlit run app.py
```

Use the existing command-line RAG interface:

```powershell
python scripts/ask_book.py "What is the difference between RAG and fine-tuning?"
```

Inspect retrieval candidates without generating an answer:

```powershell
python scripts/search_book.py
```

If the local extraction/chunks/index do not exist, the existing build sequence is:

```powershell
python scripts/extract_text.py
python scripts/chunk_book.py
python scripts/build_index.py
```

The Streamlit application itself does not perform extraction, chunking, or index building.

## FastAPI Backend

The API is a separate public-client interface over the existing `BookQAPipeline`. It
initializes the embedding model, existing Chroma collection, hybrid retriever, and local
Ollama chat model once during FastAPI lifespan. It does not rebuild the index, pull model
weights, or call a hosted LLM provider.

```mermaid
flowchart LR
    CLIENT["Remote Streamlit client"] --> HTTPS["HTTPS reverse proxy / TLS"]
    HTTPS --> API["FastAPI: /health and /api/v1/ask"]
    API --> AUTH["API-key authentication + limits"]
    AUTH --> PIPE["Existing BookQAPipeline"]
    PIPE --> RETRIEVER["HybridRetriever: Chroma + BM25/RRF"]
    RETRIEVER --> INDEX["Persistent Chroma index"]
    PIPE --> OLLAMA["Private Ollama: qwen3.5:2b"]
```

### Endpoints

| Method and path | Authentication | Purpose |
|---|---|---|
| `GET /health` | Public | Readiness states for authentication, Ollama, model, embeddings, Chroma, and pipeline. Does not return backend addresses or exception details. |
| `POST /api/v1/ask` | `X-API-Key` header | Return a grounded answer, unique page citations, retrieval scores/IDs, refusal flag, and processing time. |

Example request:

```json
{"question": "What is the difference between RAG and fine-tuning?"}
```

The response includes `answer`, `citations` (`page_number` and `chunk_ids`), and
`retrieved_sources` (page/chunk IDs and separate retrieval scores), plus `refused` and
`processing_time_ms`. It never returns retrieved chunk text or PDF images. Page citations
are source references, not an independent factual-verification result. Input validation
returns `422`; authentication failures return `401`; overloaded requests return `429`;
unavailable resources return `503`; inference timeout returns `504`.

### API configuration and local launch

Copy `.env.example` values into the process environment or configure them through the
deployment platform. The API reads environment variables directly; it does not load `.env`
files. Generate a unique secret of at least 32 characters and never commit it:

```powershell
$env:BOOKQA_API_KEY = python -c "import secrets; print(secrets.token_urlsafe(32))"
$env:BOOKQA_PROJECT_ROOT = "$PWD"
$env:BOOKQA_OLLAMA_BASE_URL = "http://127.0.0.1:11434"
uvicorn bookqa.api.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Open Swagger UI at `http://127.0.0.1:8000/docs`; use its **Authorize** control to provide
the `X-API-Key`. The public readiness probe is `http://127.0.0.1:8000/health`.

| Environment variable | Default / behavior |
|---|---|
| `BOOKQA_API_KEY` | Required for readiness and answering; at least 32 characters. |
| `BOOKQA_PROJECT_ROOT` | Repository root containing `configs/` and the existing `data/` index. |
| `BOOKQA_OLLAMA_BASE_URL` | Overrides `configs/rag.yaml`; otherwise uses its URL or `http://127.0.0.1:11434`. |
| `BOOKQA_OLLAMA_MODEL` | Overrides the configured model; defaults to `qwen3.5:2b`. |
| `BOOKQA_EMBEDDING_DEVICE` | Optional override of the embedding device in `configs/embedding.yaml`. |
| `BOOKQA_MAX_QUESTION_CHARS` | Maximum question length; default `2000`, absolute maximum `5000`. |
| `BOOKQA_MAX_REQUEST_BODY_BYTES` | Maximum JSON request body; default `32768`. |
| `BOOKQA_MAX_REQUESTS_PER_MINUTE` | Per-client, per-process rate limit; default `30`. |
| `BOOKQA_MAX_CONCURRENT_REQUESTS` | Maximum active inference jobs per worker; default `1`. |
| `BOOKQA_INFERENCE_TIMEOUT_SECONDS` | Inference deadline; default `120`. |
| `BOOKQA_QUEUE_TIMEOUT_SECONDS` | Maximum wait for an inference slot; default `5`. |

### Public deployment requirements and limitations

- Terminate **HTTPS** in a trusted reverse proxy or managed load balancer. Never send the
  API key over plain HTTP on a public network.
- Expose only the HTTPS API entry point. Keep Ollama's `11434` port, Chroma files, SSH,
  and model-management interfaces private; do not add public routes for PDF pages.
- Run one Uvicorn worker per GPU process by default. Each worker loads its own model and
  maintains its own rate limiter; multiple workers duplicate GPU memory and do not share
  rate-limit state.
- The built-in rate limiter is in-memory and per-process, not distributed. A multi-instance
  deployment needs a trusted proxy and shared rate-limit coordination. Configure Uvicorn
  to trust forwarded client IPs only from the actual proxy; never trust arbitrary
  `X-Forwarded-For` values.
- Vast.ai deployment is not performed by this repository change. The operator must
  provision GPU capacity, install Ollama and `qwen3.5:2b`, place the embedding model and
  existing Chroma/chunk files on persistent storage, configure secrets, and firewall
  internal service ports.
- Streamlit-to-API remote wiring, deployment automation, secret rotation, distributed
  rate limiting, and operational monitoring remain future work.

Run tests and code-quality checks:

```powershell
pytest -q
ruff check .
ruff format --check .
```

## Example Usage

Example question:

> What is the difference between RAG and fine-tuning?

The application returns a concise answer based on the passages it selected and includes
page references, for example:

```text
Answer:
[Generated response based on the retrieved book passages.]

Sources:
Pages [page numbers included in the supplied context]
```

The Streamlit interface also shows retrieved page numbers, context pages, semantic
relevance, BM25 score, and RRF score. Page-number citation matching indicates only that
the number occurs in the set of context pages; it is not factual claim verification.

## Current Limitations

- Only native PDF text is included in the retrieval corpus. Pages without selectable text
  do not gain OCR automatically.
- Embedded images, figures, diagrams, and tables are not separately extracted,
  interpreted, or indexed. Rendering a PDF page image is for UI display only.
- The current citation audit checks page-number membership, not semantic entailment or
  factual support.
- The BM25 and semantic relevance thresholds are configured heuristics; there is no
  comprehensive benchmark or automated answer-quality evaluator.
- The Streamlit app uses local Ollama; the optional OpenAI provider is only available
  through the backend/CLI configuration.
- `configs/default.yaml` is empty and `src/bookqa/config.py` does not provide a central
  configuration-loading abstraction.

## Future Improvements

Potential extensions, not implemented in this version:

- OCR for pages where native text extraction is insufficient.
- Embedded-image and table extraction, plus image preprocessing where necessary.
- YOLO-based layout detection for page regions.
- Multimodal RAG over text, tables, diagrams, and images.
- Agentic workflows for multi-step questions and tool use.
- Langfuse observability and trace inspection.
- Retrieval and answer evaluation with a curated benchmark and citation-support metrics.

## Project Conclusion

BookQA demonstrates a practical RAG workflow for a technical book: native text and page
metadata are extracted, content is divided into traceable chunks, local embeddings support
semantic retrieval, and BM25 contributes exact-term retrieval. RRF combines their rankings
before a bounded, source-labelled context is passed to a locally hosted language model.
The Streamlit interface makes this workflow accessible while exposing retrieval evidence
and page references.

This architecture provides a useful foundation for source-grounded learning and technical
knowledge access without requiring a hosted LLM service. Its current safeguards and page
references improve transparency, but they do not replace systematic evaluation or factual
verification. Image-aware retrieval, stronger citation validation, and evaluation are
appropriate next steps before applying the system to higher-stakes use cases.
