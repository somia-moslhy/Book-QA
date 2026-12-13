from pathlib import Path

from PIL import Image

from bookqa.ingestion.pdf_renderer import render_page


def main() -> None:
    """Compare PDF rendering at different DPI values."""

    project_root = Path(__file__).resolve().parents[1]

    pdf_path = project_root / "data" / "raw" / "ai_engineering.pdf"
    output_dir = project_root / "data" / "processed"

    output_dir.mkdir(parents=True, exist_ok=True)

    page_number = 1
    dpi_values = (72, 150, 300)

    for dpi in dpi_values:
        image = render_page(
            pdf_path=pdf_path,
            page_number=page_number,
            dpi=dpi,
        )

        height, width, channels = image.shape

        memory_bytes = image.nbytes
        memory_mib = memory_bytes / (1024**2)

        output_path = output_dir / f"page_{page_number}_{dpi}dpi.png"

        Image.fromarray(image).save(output_path)

        print(f"\n--- Rendering at {dpi} DPI ---")
        print(f"Image shape: {image.shape}")
        print(f"Width: {width} pixels")
        print(f"Height: {height} pixels")
        print(f"Channels: {channels}")
        print(f"Data type: {image.dtype}")
        print(f"Memory: {memory_bytes:,} bytes")
        print(f"Memory: {memory_mib:.2f} MiB")
        print(f"Saved image: {output_path}")


if __name__ == "__main__":
    main()
