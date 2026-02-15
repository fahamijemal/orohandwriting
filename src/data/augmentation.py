"""Data augmentation transforms for handwriting recognition training.

Uses albumentations library for flexible, composable image augmentations
that simulate real-world document degradation and handwriting variation.
"""

from __future__ import annotations

from typing import Any, Optional

import albumentations as A
import numpy as np


def get_train_transform(
    rotation_limit: int = 5,
    scale_limit: float = 0.1,
    brightness_limit: float = 0.2,
    contrast_limit: float = 0.2,
    gaussian_noise_var_limit: float = 10.0,
    elastic_alpha: float = 50.0,
    elastic_sigma: float = 5.0,
    perspective_scale: float = 0.05,
) -> A.Compose:
    """Create training augmentation pipeline.

    Simulates realistic variations found in scanned handwritten documents:
    - Slight rotation (scanner misalignment)
    - Scale variation (different paper sizes / scanning distances)
    - Brightness/contrast changes (ink fading, paper aging)
    - Gaussian noise (scanner noise)
    - Elastic deformation (handwriting style variation)
    - Perspective transform (warped paper)

    Args:
        rotation_limit: Maximum rotation in degrees.
        scale_limit: Fraction of scale change.
        brightness_limit: Maximum brightness shift.
        contrast_limit: Maximum contrast shift.
        gaussian_noise_var_limit: Maximum Gaussian noise variance.
        elastic_alpha: Elastic transform intensity.
        elastic_sigma: Elastic transform smoothness.
        perspective_scale: Perspective transform intensity.

    Returns:
        Albumentations Compose transform.
    """
    return A.Compose([
        # Geometric transforms
        A.ShiftScaleRotate(
            shift_limit=0.02,
            scale_limit=scale_limit,
            rotate_limit=rotation_limit,
            border_mode=0,  # cv2.BORDER_CONSTANT
            value=255,  # White padding for documents
            p=0.5,
        ),

        # Elastic deformation (simulates handwriting variation)
        A.ElasticTransform(
            alpha=elastic_alpha,
            sigma=elastic_sigma,
            border_mode=0,
            value=255,
            p=0.3,
        ),

        # Perspective warp (simulates non-flat paper)
        A.Perspective(
            scale=(0.02, perspective_scale),
            pad_val=255,
            p=0.2,
        ),

        # Pixel-level transforms
        A.OneOf([
            A.RandomBrightnessContrast(
                brightness_limit=brightness_limit,
                contrast_limit=contrast_limit,
                p=1.0,
            ),
            A.CLAHE(clip_limit=2.0, p=1.0),
        ], p=0.5),

        # Noise
        A.GaussNoise(
            var_limit=(0.0, gaussian_noise_var_limit),
            p=0.3,
        ),

        # Blur (simulates out-of-focus scanning)
        A.OneOf([
            A.GaussianBlur(blur_limit=(3, 5), p=1.0),
            A.MotionBlur(blur_limit=3, p=1.0),
        ], p=0.2),

        # Random erasing (simulates occlusion, stains)
        A.CoarseDropout(
            max_holes=3,
            max_height=8,
            max_width=8,
            fill_value=255,
            p=0.1,
        ),

        # Morphological-like effects
        A.OneOf([
            A.Erosion(p=1.0),
            A.Dilation(p=1.0),
        ], p=0.1),
    ])


def get_val_transform() -> A.Compose:
    """Create validation/test transform (no augmentation).

    Returns:
        Albumentations Compose transform (identity).
    """
    return A.Compose([
        # No augmentation for validation
    ])


def get_augmentation_from_config(cfg: dict[str, Any]) -> A.Compose:
    """Create augmentation pipeline from config dictionary.

    Args:
        cfg: Augmentation configuration with fields matching
             get_train_transform parameters.

    Returns:
        Albumentations Compose transform.
    """
    aug_cfg = cfg.get("augmentation", {})

    if not aug_cfg.get("enabled", True):
        return get_val_transform()

    return get_train_transform(
        rotation_limit=aug_cfg.get("rotation_limit", 5),
        scale_limit=aug_cfg.get("scale_limit", 0.1),
        brightness_limit=aug_cfg.get("brightness_limit", 0.2),
        contrast_limit=aug_cfg.get("contrast_limit", 0.2),
        gaussian_noise_var_limit=aug_cfg.get("gaussian_noise_var_limit", 10.0),
        elastic_alpha=aug_cfg.get("elastic_alpha", 50),
        elastic_sigma=aug_cfg.get("elastic_sigma", 5),
        perspective_scale=aug_cfg.get("perspective_scale", 0.05),
    )
