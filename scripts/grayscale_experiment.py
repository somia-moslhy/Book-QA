from pathlib import Path

import numpy as np
from PIL import Image

from bookqa.preprocessing.image_preprocessor import convert_to_grayscale

# Locate the project directory
project_root = Path(__file__).resolve().parents[1]

# Load the original rendered page
input_path = project_root / "data" / "processed" / "page_1_150dpi.png"

# Define the output path
output_path = project_root / "data" / "processed" / "page_1_150dpi_gray.png"

# Read the image as RGB
with Image.open(input_path) as image:
    rgb_image = np.array(image.convert("RGB"))

# Convert RGB to Grayscale
grayscale_image = convert_to_grayscale(rgb_image)

# Save the grayscale image
Image.fromarray(grayscale_image).save(output_path)

# Display image information
print("Original image:")
print("Shape:", rgb_image.shape)
print("Data type:", rgb_image.dtype)
print("Memory:", rgb_image.nbytes, "bytes")

print("\nGrayscale image:")
print("Shape:", grayscale_image.shape)
print("Data type:", grayscale_image.dtype)
print("Memory:", grayscale_image.nbytes, "bytes")

print("\nSaved image:", output_path)
