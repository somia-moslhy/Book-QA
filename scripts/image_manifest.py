import csv
from collections import Counter
from hashlib import sha256
from pathlib import Path

from PIL import Image

project_root = Path(__file__).resolve().parents[1]

images_dir = project_root / "data" / "processed" / "extracted_images"
output_path = project_root / "data" / "processed" / "image_manifest.csv"

image_files = sorted(path for path in images_dir.rglob("*") if path.is_file())

records = []

for path in image_files:
    image_hash = sha256(path.read_bytes()).hexdigest()

    with Image.open(path) as image:
        width, height = image.size
        image_format = image.format

    records.append(
        {
            "asset_id": f"img_{image_hash[:12]}",
            "page_number": int(path.name.split("_")[1]),
            "filename": path.name,
            "sha256": image_hash,
            "format": image_format,
            "width": width,
            "height": height,
            "file_size_bytes": path.stat().st_size,
        }
    )

hash_counts = Counter(record["sha256"] for record in records)

fieldnames = [
    "asset_id",
    "page_number",
    "filename",
    "sha256",
    "format",
    "width",
    "height",
    "file_size_bytes",
    "occurrence_count",
]

for record in records:
    record["occurrence_count"] = hash_counts[record["sha256"]]

with output_path.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(records)

print(f"Total occurrences: {len(records)}")
print(f"Unique assets: {len(hash_counts)}")
print(f"Manifest saved to: {output_path}")
