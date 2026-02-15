"""Text line segmentation for document images.

Extracts individual text lines from full page document images using
projection-based and deep learning approaches.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray


@dataclass
class TextLine:
    """A detected text line with its bounding box and image crop."""

    image: NDArray[np.uint8]
    x: int
    y: int
    width: int
    height: int
    line_index: int


def projection_segment(
    image: NDArray[np.uint8],
    threshold: float = 0.05,
    min_line_height: int = 20,
    merge_gap: int = 5,
) -> list[TextLine]:
    """Segment text lines using horizontal projection profile.

    Computes the row-wise sum of dark pixels and identifies text line
    regions as consecutive rows exceeding a threshold.

    Args:
        image: Binary or grayscale document image.
        threshold: Minimum fraction of row pixels to consider as text.
        min_line_height: Minimum height of a valid text line.
        merge_gap: Maximum gap (in rows) between segments to merge.

    Returns:
        List of TextLine objects sorted top to bottom.
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    h, w = gray.shape

    # Invert if white background (text should be bright for projection)
    if np.mean(gray) > 127:
        proj_img = 255 - gray
    else:
        proj_img = gray

    # Horizontal projection: sum along each row
    projection = np.sum(proj_img, axis=1).astype(np.float64)
    max_val = projection.max() if projection.max() > 0 else 1.0
    projection = projection / max_val

    # Find text line regions (rows where projection > threshold)
    text_rows = projection > threshold

    # Extract contiguous line segments
    segments: list[tuple[int, int]] = []
    in_segment = False
    start = 0

    for i in range(h):
        if text_rows[i] and not in_segment:
            start = i
            in_segment = True
        elif not text_rows[i] and in_segment:
            segments.append((start, i))
            in_segment = False

    if in_segment:
        segments.append((start, h))

    # Merge segments that are too close together
    if merge_gap > 0 and len(segments) > 1:
        merged: list[tuple[int, int]] = [segments[0]]
        for start, end in segments[1:]:
            prev_start, prev_end = merged[-1]
            if start - prev_end <= merge_gap:
                merged[-1] = (prev_start, end)
            else:
                merged.append((start, end))
        segments = merged

    # Filter by minimum height and extract line images
    lines: list[TextLine] = []
    for idx, (y_start, y_end) in enumerate(segments):
        line_height = y_end - y_start
        if line_height < min_line_height:
            continue

        line_img = image[y_start:y_end, :]
        lines.append(
            TextLine(
                image=line_img,
                x=0,
                y=y_start,
                width=w,
                height=line_height,
                line_index=idx,
            )
        )

    return lines


def contour_segment(
    image: NDArray[np.uint8],
    min_line_height: int = 20,
    max_line_height: int = 200,
) -> list[TextLine]:
    """Segment text lines using contour detection.

    Uses morphological operations to connect text into line-level blobs,
    then finds bounding boxes via contour detection.

    Args:
        image: Binary document image.
        min_line_height: Minimum height of a valid text line.
        max_line_height: Maximum height of a valid text line.

    Returns:
        List of TextLine objects sorted top to bottom.
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # Invert for contour finding (text should be white)
    if np.mean(gray) > 127:
        binary = 255 - gray
    else:
        binary = gray

    # Apply threshold
    _, binary = cv2.threshold(binary, 127, 255, cv2.THRESH_BINARY)

    # Dilate horizontally to connect characters into lines
    h, w = binary.shape
    kernel_width = max(w // 10, 50)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_width, 1))
    dilated = cv2.dilate(binary, kernel, iterations=2)

    # Dilate slightly vertically to merge close lines
    kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3))
    dilated = cv2.dilate(dilated, kernel_v, iterations=1)

    # Find contours
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Extract bounding boxes and sort by y-coordinate
    boxes = []
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if min_line_height <= bh <= max_line_height:
            boxes.append((x, y, bw, bh))

    boxes.sort(key=lambda b: b[1])

    # Extract line images
    lines: list[TextLine] = []
    for idx, (x, y, bw, bh) in enumerate(boxes):
        # Add small vertical padding
        y_start = max(0, y - 2)
        y_end = min(image.shape[0], y + bh + 2)
        line_img = image[y_start:y_end, :]

        lines.append(
            TextLine(
                image=line_img,
                x=0,
                y=y_start,
                width=image.shape[1],
                height=y_end - y_start,
                line_index=idx,
            )
        )

    return lines


def segment_lines(
    image: NDArray[np.uint8],
    method: str = "projection",
    **kwargs,
) -> list[TextLine]:
    """Segment a document image into text lines.

    Args:
        image: Input document image.
        method: Segmentation method ('projection' or 'contour').
        **kwargs: Additional parameters for the selected method.

    Returns:
        List of TextLine objects.
    """
    if method == "projection":
        return projection_segment(image, **kwargs)
    elif method == "contour":
        return contour_segment(image, **kwargs)
    else:
        raise ValueError(f"Unknown segmentation method '{method}'.")
