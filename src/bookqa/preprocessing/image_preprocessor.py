import cv2
import numpy as np


def convert_to_grayscale(image: np.ndarray) -> np.ndarray:
    """
    Convert an RGB image into a grayscale image.

    Args:
        image: RGB image represented as a NumPy array.

    Returns:
        Grayscale image represented as a NumPy array.
    """
    grayscale = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    return grayscale


def apply_gaussian_blur(
    image: np.ndarray,
    kernel_size: tuple[int, int] = (3, 3),
) -> np.ndarray:
    """
    Apply Gaussian blur to reduce image noise.

    Args:
        image: Grayscale image represented as a NumPy array.
        kernel_size: Size of the Gaussian kernel.

    Returns:
        Blurred image represented as a NumPy array.
    """
    blurred = cv2.GaussianBlur(
        image,
        kernel_size,
        sigmaX=0,
    )

    return blurred
