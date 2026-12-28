import numpy as np

from bookqa.preprocessing.image_preprocessor import (
    apply_gaussian_blur,
    convert_to_grayscale,
)


def test_convert_to_grayscale_returns_2d_image():
    image = np.zeros((800, 600, 3), dtype=np.uint8)

    result = convert_to_grayscale(image)

    assert result.shape == (800, 600)


def test_convert_to_grayscale_preserves_image_dimensions():
    image = np.zeros((800, 600, 3), dtype=np.uint8)

    result = convert_to_grayscale(image)

    assert result.dtype == np.uint8
    assert result.shape[:2] == image.shape[:2]


def test_apply_gaussian_blur_preserves_shape_and_dtype():
    image = np.full((5, 5), 255, dtype=np.uint8)

    result = apply_gaussian_blur(image)

    assert result.shape == image.shape
    assert result.dtype == image.dtype


def test_apply_gaussian_blur_smooths_isolated_noise():
    image = np.full((5, 5), 255, dtype=np.uint8)

    # Add an isolated black pixel (noise)
    image[2, 2] = 0

    result = apply_gaussian_blur(image)

    # The isolated black pixel should become less dark
    assert 0 < result[2, 2] < 255
