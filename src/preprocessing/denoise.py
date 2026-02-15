"""Noise reduction for document images.

Provides filtering methods to clean document images affected by
scanner noise, paper texture, stains, and other artifacts.
"""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray


def gaussian_denoise(
    image: NDArray[np.uint8],
    kernel_size: int = 3,
) -> NDArray[np.uint8]:
    """Apply Gaussian blur for noise reduction.

    Effective for reducing Gaussian (sensor) noise. Preserves edges
    less than median filtering but handles continuous noise well.

    Args:
        image: Input image (grayscale or color).
        kernel_size: Size of Gaussian kernel (must be odd).

    Returns:
        Denoised image.
    """
    if kernel_size % 2 == 0:
        kernel_size += 1
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)


def median_denoise(
    image: NDArray[np.uint8],
    kernel_size: int = 3,
) -> NDArray[np.uint8]:
    """Apply median filtering for noise reduction.

    Excellent for removing salt-and-pepper noise while preserving edges.
    Preferred for document images with speckle noise.

    Args:
        image: Input image (grayscale or color).
        kernel_size: Size of median kernel (must be odd).

    Returns:
        Denoised image.
    """
    if kernel_size % 2 == 0:
        kernel_size += 1
    return cv2.medianBlur(image, kernel_size)


def bilateral_denoise(
    image: NDArray[np.uint8],
    d: int = 9,
    sigma_color: float = 75.0,
    sigma_space: float = 75.0,
) -> NDArray[np.uint8]:
    """Apply bilateral filtering for edge-preserving noise reduction.

    Smooths within regions while keeping edges sharp. More computationally
    expensive but produces superior results for document images.

    Args:
        image: Input image (grayscale or color).
        d: Diameter of each pixel neighborhood.
        sigma_color: Filter sigma in the color space.
        sigma_space: Filter sigma in the coordinate space.

    Returns:
        Denoised image.
    """
    return cv2.bilateralFilter(image, d, sigma_color, sigma_space)


def morphological_clean(
    image: NDArray[np.uint8],
    kernel_size: int = 2,
) -> NDArray[np.uint8]:
    """Apply morphological opening to remove small noise artifacts.

    Opening (erosion followed by dilation) removes small bright spots
    on dark background, useful for cleaning binary images.

    Args:
        image: Binary input image.
        kernel_size: Size of the structuring element.

    Returns:
        Cleaned image.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    return cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)


def denoise(
    image: NDArray[np.uint8],
    gaussian_kernel: int = 3,
    median_kernel: int = 3,
    use_bilateral: bool = False,
) -> NDArray[np.uint8]:
    """Apply a sequence of denoising filters.

    Default pipeline: Gaussian blur followed by median filter.

    Args:
        image: Input image.
        gaussian_kernel: Gaussian blur kernel size.
        median_kernel: Median filter kernel size.
        use_bilateral: If True, use bilateral filter instead of Gaussian.

    Returns:
        Denoised image.
    """
    if use_bilateral:
        result = bilateral_denoise(image)
    else:
        result = gaussian_denoise(image, gaussian_kernel)

    result = median_denoise(result, median_kernel)
    return result
