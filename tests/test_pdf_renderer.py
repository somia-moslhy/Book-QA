from pathlib import Path

import numpy as np
import pymupdf
import pytest

from bookqa.ingestion.pdf_renderer import render_page


def create_sample_pdf(pdf_path: Path) -> None:
    """Create a small synthetic PDF for testing."""
    with pymupdf.open() as document:
        page = document.new_page(width=200, height=100)
        page.insert_text((20, 40), "BOOKQA test")
        document.save(pdf_path)


def test_render_page_returns_rgb_numpy_array(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample.pdf"
    create_sample_pdf(pdf_path)

    image = render_page(pdf_path, page_number=1, dpi=72)

    assert isinstance(image, np.ndarray)
    assert image.shape == (100, 200, 3)
    assert image.dtype == np.uint8


def test_render_page_respects_dpi(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample.pdf"
    create_sample_pdf(pdf_path)

    image = render_page(pdf_path, page_number=1, dpi=144)

    assert image.shape == (200, 400, 3)


def test_render_page_raises_for_missing_pdf(tmp_path: Path) -> None:
    pdf_path = tmp_path / "missing.pdf"

    with pytest.raises(FileNotFoundError):
        render_page(pdf_path, page_number=1)


def test_render_page_rejects_invalid_page_number(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample.pdf"
    create_sample_pdf(pdf_path)

    with pytest.raises(ValueError, match="at least 1"):
        render_page(pdf_path, page_number=0)


def test_render_page_rejects_nonexistent_page(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample.pdf"
    create_sample_pdf(pdf_path)

    with pytest.raises(ValueError, match="does not exist"):
        render_page(pdf_path, page_number=2)


def test_render_page_rejects_invalid_dpi(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample.pdf"
    create_sample_pdf(pdf_path)

    with pytest.raises(ValueError, match="greater than 0"):
        render_page(pdf_path, page_number=1, dpi=0)
