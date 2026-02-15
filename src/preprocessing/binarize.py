"""Document image binarization methods.

Converts grayscale document images to binary (black text on white background)
using various thresholding techniques suited for handwritten documents.
"""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray


def otsu_binarize(image: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Apply Otsu's automatic thresholding.

    Best for documents with bimodal intensity distributions (clear contrast
    between text and background).

    Args:
        image: Grayscale input image (H, W), dtype uint8.

    Returns:
        Binary image (H, W) with values 0 or 255.
    """
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def sauvola_binarize(
    image: NDArray[np.uint8],
    window_size: int = 25,
    k: float = 0.2,
    r: float = 128.0,
) -> NDArray[np.uint8]:
    """Apply Sauvola adaptive local thresholding.

    Better than Otsu for documents with uneven illumination, stains, or
    faded regions. Computes a local threshold for each pixel based on
    the mean and standard deviation in a neighborhood.

    Args:
        image: Grayscale input image (H, W), dtype uint8.
        window_size: Size of the local neighborhood (must be odd).
        k: Sensitivity parameter (0.2 works well for documents).
        r: Dynamic range of standard deviation (128 for uint8 images).

    Returns:
        Binary image (H, W) with values 0 or 255.
    """
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Ensure window size is odd
    if window_size % 2 == 0:
        window_size += 1

    img_float = image.astype(np.float64)

    # Compute local mean using box filter
    mean = cv2.blur(img_float, (window_size, window_size))

    # Compute local standard deviation
    mean_sq = cv2.blur(img_float ** 2, (window_size, window_size))
    std = np.sqrt(np.maximum(mean_sq - mean ** 2, 0))

    # Sauvola threshold: T = mean * (1 + k * (std / r - 1))
    threshold = mean * (1.0 + k * (std / r - 1.0))

    binary = np.where(img_float > threshold, 255, 0).astype(np.uint8)
    return binary


def adaptive_binarize(
    image: NDArray[np.uint8],
    block_size: int = 31,
    c: float = 10.0,
) -> NDArray[np.uint8]:
    """Apply OpenCV adaptive Gaussian thresholding.

    A simpler alternative to Sauvola that uses Gaussian-weighted neighborhood.

    Args:
        image: Grayscale input image (H, W), dtype uint8.
        block_size: Size of the neighborhood area (must be odd).
        c: Constant subtracted from the mean threshold.

    Returns:
        Binary image (H, W) with values 0 or 255.
    """
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    if block_size % 2 == 0:
        block_size += 1

    binary = cv2.adaptiveThreshold(
        image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block_size, c
    )
    return binary


def binarize(
    image: NDArray[np.uint8],
    method: str = "otsu",
    **kwargs,
) -> NDArray[np.uint8]:
    """Binarize a document image using the specified method.

    Args:
        image: Grayscale input image.
        method: One of 'otsu', 'sauvola', 'adaptive'.
        **kwargs: Additional parameters passed to the selected method.

    Returns:
        Binary image (H, W) with values 0 or 255.

    Raises:
        ValueError: If method is not recognized.
    """
    methods = {
        "otsu": otsu_binarize,
        "sauvola": sauvola_binarize,
        "adaptive": adaptive_binarize,
    }

    if method not in methods:
        raise ValueError(f"Unknown binarization method '{method}'. Choose from {list(methods)}")

    return methods[method](image, **kwargs)
