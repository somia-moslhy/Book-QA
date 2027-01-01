from html import escape
from pathlib import Path
from time import perf_counter
from typing import Any

import httpx
import ollama
import pymupdf
import streamlit as st
from numpy import ndarray

from bookqa.ingestion.pdf_renderer import render_page
from bookqa.ui.service import (
    AnswerDisplay,
    AppResources,
    AppSetupError,
    answer_question,
    clear_conversation_state,
    load_app_resources,
)

PROJECT_ROOT = Path(__file__).resolve().parent
SAMPLE_QUESTIONS = (
    "What is the difference between RAG and fine-tuning?",
    "How can retrieval help reduce hallucinations?",
    "When should a team consider fine-tuning a model?",
)


@st.cache_resource(show_spinner="Connecting to the local BookQA services...")
def get_app_resources(project_root: str) -> AppResources:
    """Cache models, retrieval index, and pipeline for the Streamlit process."""
    return load_app_resources(Path(project_root))


@st.cache_data(show_spinner=False)
def get_page_image(pdf_path: str, page_number: int) -> ndarray:
    """Cache rendered page images across Streamlit reruns."""
    return render_page(pdf_path, page_number, dpi=120)


def _format_pages(pages: tuple[int, ...] | list[int]) -> str:
    return ", ".join(str(page) for page in pages)


def _physical_pages(pages: tuple[int, ...] | list[int]) -> str:
    return ", ".join(f"p. {page}" for page in pages)


def _show_health(resources: AppResources) -> None:
    health_items = (
        ("Ollama server", resources.health.ollama_server),
        ("Configured language model", resources.health.language_model),
        ("Embedding model", resources.health.embedding_model),
        ("Chroma vector database", resources.health.vector_database),
        ("RAG pipeline", resources.health.rag_pipeline),
        ("Source PDF", resources.health.source_pdf),
    )
    labels = {
        "ready": "Ready",
        "unavailable": "Unavailable",
        "not_checked": "Not checked",
    }
    for name, indicator in health_items:
        state_label = labels[indicator.state]
        st.markdown(
            f"""
            <div class="bookqa-health-row">
                <span>{escape(name)}</span>
                <span class="bookqa-health-badge {indicator.state}">{state_label}</span>
            </div>
            <div class="bookqa-health-details">{escape(indicator.details)}</div>
            """,
            unsafe_allow_html=True,
        )


def _show_answer(
    display: AnswerDisplay,
    message_id: int,
    resources: AppResources,
    generation_seconds: float | None = None,
) -> None:
    st.markdown(display.answer)
    audit = display.citation_audit

    if generation_seconds is not None:
        st.caption(f"Answer generated in {generation_seconds:.2f} seconds.")

    if not display.is_refusal:
        if audit.cited_pages:
            st.markdown("**Sources · physical PDF pages:** " + _physical_pages(audit.cited_pages))
        elif display.context_pages:
            st.markdown(
                "**Context supplied · physical PDF pages:** "
                + _physical_pages(display.context_pages)
            )
            st.caption("No explicit page citations were detected in the answer.")

        if audit.cited_pages:
            st.caption(
                "Page-reference check only: it matches cited page numbers to the context "
                "supplied to the model; it does not verify factual support."
            )
            if audit.matched_pages:
                st.caption("Matched to context: " + _physical_pages(audit.matched_pages))
            if audit.unmatched_pages:
                st.warning(
                    "Not present in supplied context: " + _physical_pages(audit.unmatched_pages)
                )

    with st.expander("Retrieved pages and relevance details"):
        st.write("**Retrieved pages:** " + (_format_pages(display.retrieved_pages) or "None"))
        st.write(
            "**Pages included in answer context:** "
            + (_format_pages(display.context_pages) or "None")
        )
        if display.retrieved_chunks:
            st.dataframe(
                [
                    {
                        "Chunk": chunk["chunk_id"],
                        "Page": chunk["page_number"],
                        "Semantic relevance": chunk["semantic_relevance"],
                        "BM25 score": chunk["bm25_score"],
                        "RRF score": chunk["rrf_score"],
                        "Matched by": ", ".join(chunk["matched_by"]),
                    }
                    for chunk in display.retrieved_chunks
                ],
                hide_index=True,
                width="stretch",
            )

    pages_to_show = sorted(set(display.context_pages) | set(audit.cited_pages))
    if resources.pdf_page_count is not None:
        pages_to_show = [page for page in pages_to_show if 1 <= page <= resources.pdf_page_count]
    if display.is_refusal:
        pages_to_show = []
    if pages_to_show:
        with st.expander("Inspect source PDF pages"):
            if resources.health.source_pdf.state != "ready":
                st.warning(resources.health.source_pdf.details)
            else:
                selected_page = st.selectbox(
                    "Select a physical PDF page",
                    pages_to_show,
                    key=f"source_page_{message_id}",
                )
                try:
                    image = get_page_image(str(resources.pdf_path), selected_page)
                except (
                    FileNotFoundError,
                    OSError,
                    ValueError,
                    RuntimeError,
                    pymupdf.FileDataError,
                ) as exc:
                    st.error(f"Could not render PDF page {selected_page}: {exc}")
                else:
                    st.image(
                        image,
                        caption=f"AI Engineering · physical PDF page {selected_page}",
                        width="stretch",
                    )
                if not audit.matched_pages:
                    st.caption(
                        "Displayed pages were supplied as context; no page-reference match "
                        "was found in the answer."
                    )


def _render_message(
    message: dict[str, Any],
    message_id: int,
    resources: AppResources,
) -> None:
    role = str(message["role"])
    with st.chat_message(role):
        if role == "user":
            st.markdown(str(message["content"]))
        else:
            display = message["display"]
            if not isinstance(display, AnswerDisplay):
                st.error("This saved answer has an unsupported session format.")
                return
            elapsed = message.get("generation_seconds")
            _show_answer(
                display,
                message_id,
                resources,
                float(elapsed) if elapsed is not None else None,
            )


def _load_resources() -> AppResources | None:
    try:
        return get_app_resources(str(PROJECT_ROOT))
    except AppSetupError as exc:
        st.error(str(exc))
        st.info(
            "Confirm the local configs and existing Chroma index are present. "
            "BookQA does not rebuild the index when the UI starts."
        )
        return None


def main() -> None:
    """Render the BookQA chat application."""
    st.set_page_config(
        page_title="BookQA — Intelligent Book Assistant",
        page_icon="📘",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        .stApp { background: #f6f8fb; }
        section[data-testid="stSidebar"] { background: #101d31; }
        section[data-testid="stSidebar"] > div { background: #101d31; }
        section[data-testid="stSidebar"] .stMarkdown p,
        section[data-testid="stSidebar"] .stMarkdown h1,
        section[data-testid="stSidebar"] .stMarkdown h2,
        section[data-testid="stSidebar"] .stMarkdown h3,
        section[data-testid="stSidebar"] .stMarkdown li,
        section[data-testid="stSidebar"] .stCaption,
        section[data-testid="stSidebar"] [data-testid="stMetricLabel"],
        section[data-testid="stSidebar"] [data-testid="stMetricValue"] {
            color: #e8eff9;
        }
        [data-testid=stSidebar] button[data-testid^=stBaseButton] {
            color: #f4f7fc !important;
            background: #233955 !important;
            border: 1px solid #607897 !important;
            border-radius: 10px;
            min-height: 2.5rem;
            text-align: left;
        }
        [data-testid=stSidebar] button[data-testid^=stBaseButton]:hover:not(:disabled) {
            color: #ffffff !important;
            background: #314b6c !important;
            border-color: #a9c3e5 !important;
        }
        [data-testid=stSidebar] button[data-testid^=stBaseButton]:focus-visible {
            outline: 3px solid #ffd166 !important;
            outline-offset: 2px;
        }
        [data-testid=stSidebar] button[data-testid^=stBaseButton]:disabled {
            color: #c0cad8 !important;
            background: #1b2a40 !important;
            border-color: #40516a !important;
            opacity: 1;
            cursor: not-allowed;
        }
        .bookqa-health-row {
            display: flex; align-items: center; justify-content: space-between;
            gap: .5rem; margin-top: .65rem; color: #eef4ff; font-size: .88rem;
        }
        .bookqa-health-badge {
            border-radius: 999px; padding: .12rem .5rem;
            font-size: .74rem; font-weight: 700; white-space: nowrap;
        }
        .bookqa-health-badge.ready { color: #bdf3d6; background: #174b3a; }
        .bookqa-health-badge.unavailable { color: #ffd5d9; background: #63343b; }
        .bookqa-health-badge.not_checked { color: #edf1f7; background: #46546a; }
        .bookqa-health-details {
            color: #c5d0df; font-size: .76rem; line-height: 1.4;
            margin: .15rem 0 .35rem;
        }
        .main .block-container { padding-top: 2rem; padding-bottom: 3rem; }
        .bookqa-eyebrow {
            color: #5274a5; font-size: .78rem; font-weight: 700;
            letter-spacing: .12em; text-transform: uppercase;
        }
        .bookqa-subtitle { color: #5d6b82; margin-top: -.5rem; }
        div[data-testid="stChatMessage"] {
            background: white; border: 1px solid #e5eaf1; border-radius: 16px;
            padding: 1rem 1.15rem; margin-bottom: .8rem;
        }
        div.stButton > button {
            border-radius: 10px; border: 1px solid #dce4ef;
            min-height: 2.5rem; text-align: left;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []

    with st.sidebar:
        st.markdown("## 📘 BookQA")
        st.caption("Your local, source-grounded book companion")
        if st.button(
            "Clear chat",
            width="stretch",
            help=(
                "Clear conversation messages and page selections. "
                "Local models and the index stay loaded."
            ),
        ):
            clear_conversation_state(st.session_state)
            st.rerun()
        if st.button(
            "Reload local services",
            width="stretch",
            help=(
                "Recheck Ollama and reinitialize local resources using the existing index. "
                "Chat history is kept."
            ),
        ):
            get_app_resources.clear()
            st.rerun()

    resources = _load_resources()
    if resources is None:
        st.stop()

    with st.sidebar:
        st.divider()
        st.markdown("### Book")
        st.markdown("**AI Engineering**")
        st.caption("Building Applications with Foundation Models")
        st.caption("Chip Huyen")

        st.markdown("### Local system")
        st.caption(f"Configured Ollama model: `{resources.model_name}`")
        _show_health(resources)

        st.markdown("### Index statistics")
        st.metric("Text chunks", f"{resources.chunk_count:,}")
        st.metric("Vector documents", f"{resources.vector_document_count:,}")
        st.metric("Pages represented", f"{resources.indexed_page_count:,}")

    st.markdown(
        '<p class="bookqa-eyebrow">Local retrieval-augmented generation</p>', unsafe_allow_html=True
    )
    st.title("BookQA — Intelligent Book Assistant")
    st.markdown(
        '<p class="bookqa-subtitle">Ask questions about Chip Huyen’s '
        "<em>AI Engineering</em>. Answers use your local book index and Ollama model.</p>",
        unsafe_allow_html=True,
    )

    st.markdown("**Try a question**")
    sample_columns = st.columns(len(SAMPLE_QUESTIONS))
    selected_question: str | None = None
    for column, question in zip(sample_columns, SAMPLE_QUESTIONS, strict=True):
        if column.button(question, disabled=resources.pipeline is None):
            selected_question = question

    for message_id, message in enumerate(st.session_state.messages):
        _render_message(message, message_id, resources)

    prompt = st.chat_input(
        "Ask a question about AI Engineering...",
        disabled=resources.pipeline is None,
    )
    question = selected_question or prompt
    if question and resources.pipeline is not None:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            started_at = perf_counter()
            try:
                with st.spinner("Searching the book and preparing an answer..."):
                    display = answer_question(resources.pipeline, question)
            except (httpx.HTTPError, ollama.ResponseError, ConnectionError, TimeoutError) as exc:
                st.error(f"Could not reach the local Ollama model. Check Ollama and retry. {exc}")
            except (RuntimeError, ValueError, OSError) as exc:
                st.error(f"BookQA could not answer this question: {exc}")
            else:
                generation_seconds = perf_counter() - started_at
                _show_answer(
                    display,
                    len(st.session_state.messages),
                    resources,
                    generation_seconds,
                )
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "display": display,
                        "generation_seconds": generation_seconds,
                    }
                )

    st.caption(
        "BookQA searches the indexed text and shows page references. "
        "A page-number match is not a guarantee that every factual claim is verified."
    )


if __name__ == "__main__":
    main()
