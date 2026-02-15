"""Image normalization for consistent model input.

Resizes text line images to a fixed height while preserving aspect ratio,
and applies padding to reach a uniform width for batching.
"""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray


def resize_to_height(
    image: NDArray[np.uint8],
    target_height: int = 64,
    keep_aspect_ratio: bool = True,
    max_width: int | None = 800,
) -> NDArray[np.uint8]:
    """Resize image to a fixed height, preserving aspect ratio.

    Args:
        image: Input image (H, W) or (H, W, C).
        target_height: Desired output height in pixels.
        keep_aspect_ratio: If True, scale width proportionally.
        max_width: Maximum output width (crop or resize if exceeded).

    Returns:
        Resized image with height = target_height.
    """
    h, w = image.shape[:2]

    if h == 0 or w == 0:
        return image

    if keep_aspect_ratio:
        scale = target_height / h
        new_w = max(1, int(w * scale))

        if max_width is not None and new_w > max_width:
            new_w = max_width

        resized = cv2.resize(image, (new_w, target_height), interpolation=cv2.INTER_LINEAR)
    else:
        new_w = max_width or w
        resized = cv2.resize(image, (new_w, target_height), interpolation=cv2.INTER_LINEAR)

    return resized


def pad_to_width(
    image: NDArray[np.uint8],
    target_width: int,
    pad_value: int = 255,
    pad_side: str = "right",
) -> NDArray[np.uint8]:
    """Pad image to a fixed width.

    Args:
        image: Input image (H, W) or (H, W, C).
        target_width: Desired output width.
        pad_value: Pixel value for padding (255 = white for documents).
        pad_side: 'right', 'left', or 'both'.

    Returns:
        Padded image with width = target_width.
    """
    h, w = image.shape[:2]

    if w >= target_width:
        return image[:, :target_width]

    pad_amount = target_width - w

    if len(image.shape) == 3:
        pad_shape_left = (h, 0, image.shape[2])
        pad_shape_right = (h, 0, image.shape[2])
    else:
        pad_shape_left = (h, 0)
        pad_shape_right = (h, 0)

    if pad_side == "right":
        if len(image.shape) == 3:
            pad = np.full((h, pad_amount, image.shape[2]), pad_value, dtype=image.dtype)
        else:
            pad = np.full((h, pad_amount), pad_value, dtype=image.dtype)
        result = np.concatenate([image, pad], axis=1)
    elif pad_side == "left":
        if len(image.shape) == 3:
            pad = np.full((h, pad_amount, image.shape[2]), pad_value, dtype=image.dtype)
        else:
            pad = np.full((h, pad_amount), pad_value, dtype=image.dtype)
        result = np.concatenate([pad, image], axis=1)
    elif pad_side == "both":
        left_pad = pad_amount // 2
        right_pad = pad_amount - left_pad
        if len(image.shape) == 3:
            left = np.full((h, left_pad, image.shape[2]), pad_value, dtype=image.dtype)
            right = np.full((h, right_pad, image.shape[2]), pad_value, dtype=image.dtype)
        else:
            left = np.full((h, left_pad), pad_value, dtype=image.dtype)
            right = np.full((h, right_pad), pad_value, dtype=image.dtype)
        result = np.concatenate([left, image, right], axis=1)
    else:
        raise ValueError(f"Unknown pad_side '{pad_side}'. Choose 'right', 'left', or 'both'.")

    return result


def normalize_pixel_values(
    image: NDArray[np.uint8],
    mean: float = 0.5,
    std: float = 0.5,
) -> NDArray[np.float32]:
    """Normalize pixel values to float32 with given mean and std.

    Args:
        image: Input image with uint8 values [0, 255].
        mean: Target mean after normalization.
        std: Target standard deviation after normalization.

    Returns:
        Normalized float32 image.
    """
    normalized = image.astype(np.float32) / 255.0
    normalized = (normalized - mean) / std
    return normalized


def normalize_image(
    image: NDArray[np.uint8],
    target_height: int = 64,
    target_width: int | None = None,
    padding: int = 16,
    keep_aspect_ratio: bool = True,
    max_width: int = 800,
    pad_value: int = 255,
) -> NDArray[np.uint8]:
    """Full normalization pipeline: resize + pad.

    Args:
        image: Input text line image.
        target_height: Desired height.
        target_width: If specified, pad to this width. Otherwise pad with padding.
        padding: Extra padding on each side.
        keep_aspect_ratio: Preserve original aspect ratio.
        max_width: Maximum width after resize.
        pad_value: Padding pixel value.

    Returns:
        Normalized image.
    """
    # Resize to target height
    resized = resize_to_height(
        image,
        target_height=target_height,
        keep_aspect_ratio=keep_aspect_ratio,
        max_width=max_width,
    )

    # Add padding
    if padding > 0:
        h, w = resized.shape[:2]
        if len(resized.shape) == 3:
            padded = np.full(
                (h, w + 2 * padding, resized.shape[2]), pad_value, dtype=resized.dtype
            )
            padded[:, padding : padding + w, :] = resized
        else:
            padded = np.full((h, w + 2 * padding), pad_value, dtype=resized.dtype)
            padded[:, padding : padding + w] = resized
        resized = padded

    # Pad to target width if specified
    if target_width is not None:
        resized = pad_to_width(resized, target_width, pad_value=pad_value)

    return resized
