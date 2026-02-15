"""Skew detection and correction for document images.

Scanned documents are often slightly rotated. This module detects the
skew angle using multiple methods and corrects it by rotating the image.
"""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray


def detect_skew_hough(
    image: NDArray[np.uint8],
    max_angle: float = 15.0,
) -> float:
    """Detect skew angle using Hough line transform.

    Finds dominant line orientations in the image and computes the
    median deviation from horizontal.

    Args:
        image: Binary or grayscale image.
        max_angle: Maximum expected skew angle in degrees.

    Returns:
        Estimated skew angle in degrees.
    """
    # Ensure binary image with edges
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    edges = cv2.Canny(gray, 50, 150, apertureSize=3)

    # Detect lines using probabilistic Hough transform
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=100,
        minLineLength=gray.shape[1] // 8,
        maxLineGap=20,
    )

    if lines is None or len(lines) == 0:
        return 0.0

    # Compute angles of detected lines
    angles = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        if x2 - x1 == 0:
            continue
        angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        if abs(angle) <= max_angle:
            angles.append(angle)

    if not angles:
        return 0.0

    return float(np.median(angles))


def detect_skew_projection(
    image: NDArray[np.uint8],
    angle_range: float = 15.0,
    angle_step: float = 0.5,
) -> float:
    """Detect skew angle using horizontal projection profile variance.

    Rotates the image at various angles and finds the angle that
    maximizes the variance of the horizontal projection profile,
    indicating the best text line alignment.

    Args:
        image: Binary image (black text on white).
        angle_range: Range of angles to search (symmetric around 0).
        angle_step: Step size for angle search in degrees.

    Returns:
        Estimated skew angle in degrees.
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # Invert if needed (text should be white)
    if np.mean(gray) > 127:
        gray = 255 - gray

    h, w = gray.shape
    best_angle = 0.0
    best_score = -1.0

    angles = np.arange(-angle_range, angle_range + angle_step, angle_step)

    for angle in angles:
        # Rotate image
        center = (w // 2, h // 2)
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(
            gray, rotation_matrix, (w, h), borderValue=0
        )

        # Compute horizontal projection profile
        projection = np.sum(rotated, axis=1).astype(np.float64)

        # Score: variance of projection (higher = better alignment)
        score = np.var(projection)
        if score > best_score:
            best_score = score
            best_angle = angle

    return float(best_angle)


def correct_skew(
    image: NDArray[np.uint8],
    angle: float,
    border_value: int = 255,
) -> NDArray[np.uint8]:
    """Rotate image to correct detected skew.

    Args:
        image: Input image.
        angle: Skew angle in degrees (positive = counter-clockwise).
        border_value: Value to fill the border after rotation.

    Returns:
        Deskewed image.
    """
    if abs(angle) < 0.1:
        return image

    h, w = image.shape[:2]
    center = (w // 2, h // 2)

    rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

    # Compute new image dimensions to avoid cropping
    cos_val = abs(rotation_matrix[0, 0])
    sin_val = abs(rotation_matrix[0, 1])
    new_w = int(h * sin_val + w * cos_val)
    new_h = int(h * cos_val + w * sin_val)

    # Adjust the rotation matrix for the new dimensions
    rotation_matrix[0, 2] += (new_w - w) / 2
    rotation_matrix[1, 2] += (new_h - h) / 2

    if len(image.shape) == 3:
        border = (border_value, border_value, border_value)
    else:
        border = border_value

    deskewed = cv2.warpAffine(
        image, rotation_matrix, (new_w, new_h), borderValue=border
    )
    return deskewed


def deskew(
    image: NDArray[np.uint8],
    method: str = "hough",
    max_angle: float = 15.0,
) -> tuple[NDArray[np.uint8], float]:
    """Detect and correct document skew.

    Args:
        image: Input document image.
        method: Detection method ('hough' or 'projection').
        max_angle: Maximum expected skew angle.

    Returns:
        Tuple of (deskewed image, detected angle in degrees).
    """
    if method == "hough":
        angle = detect_skew_hough(image, max_angle=max_angle)
    elif method == "projection":
        angle = detect_skew_projection(image, angle_range=max_angle)
    else:
        raise ValueError(f"Unknown deskew method '{method}'. Choose 'hough' or 'projection'.")

    corrected = correct_skew(image, angle)
    return corrected, angle
