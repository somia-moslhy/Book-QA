from pathlib import Path

import numpy as np
import pymupdf


def render_page(
    pdf_path: str | Path,
    page_number: int,
    dpi: int = 150,
) -> np.ndarray:
    """
    Render one PDF page as an RGB NumPy array.

    Args:
        pdf_path: Path to the input PDF.
        page_number: Page number, starting from 1.
        dpi: Rendering resolution.

    Returns:
        RGB image represented as a NumPy array.

    Raises:
        FileNotFoundError: If the PDF does not exist.
        ValueError: If the page number or DPI is invalid.
    """
    pdf_path = Path(pdf_path)

    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    if page_number < 1:
        raise ValueError("Page number must be at least 1.")

    if dpi <= 0:
        raise ValueError("DPI must be greater than 0.")

    with pymupdf.open(pdf_path) as document:
        if page_number > len(document):
            raise ValueError(
                f"Page {page_number} does not exist. The PDF contains {len(document)} pages."
            )

        page = document.load_page(page_number - 1)

        zoom = dpi / 72
        matrix = pymupdf.Matrix(zoom, zoom)

        pixmap = page.get_pixmap(
            matrix=matrix,
            colorspace=pymupdf.csRGB,
            alpha=False,
        )

        image = np.frombuffer(
            pixmap.samples,
            dtype=np.uint8,
        ).reshape(
            pixmap.height,
            pixmap.width,
            3,
        )

        return image.copy()
