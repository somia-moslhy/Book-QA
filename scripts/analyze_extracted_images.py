from collections import defaultdict
from hashlib import sha256
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]

images_dir = project_root / "data" / "processed" / "extracted_images"

image_files = [path for path in images_dir.rglob("*") if path.is_file()]

hash_groups = defaultdict(list)

for image_path in image_files:
    image_hash = sha256(image_path.read_bytes()).hexdigest()
    hash_groups[image_hash].append(image_path)

unique_images = len(hash_groups)
duplicate_groups = {
    image_hash: paths for image_hash, paths in hash_groups.items() if len(paths) > 1
}

print(f"Total extracted files: {len(image_files)}")
print(f"Unique images: {unique_images}")
print(f"Duplicate groups: {len(duplicate_groups)}")

print("\nDuplicate details:")

for index, paths in enumerate(duplicate_groups.values(), start=1):
    print(f"\nGroup {index}:")
    for path in paths:
        print(f"  - {path.name}")

print("\nAnalysis completed. No files were deleted.")
