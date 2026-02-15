"""Complete preprocessing pipeline orchestrator.

Chains together all preprocessing steps (denoise, binarize, deskew,
segment, normalize) with configurable settings.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import cv2
import numpy as np
from numpy.typing import NDArray
from omegaconf import DictConfig

from src.preprocessing.binarize import binarize
from src.preprocessing.denoise import denoise
from src.preprocessing.deskew import deskew
from src.preprocessing.normalize import normalize_image
from src.preprocessing.segment import TextLine, segment_lines


@dataclass
class PreprocessingResult:
    """Result of the preprocessing pipeline."""

    original: NDArray[np.uint8]
    processed: NDArray[np.uint8]
    lines: list[TextLine] = field(default_factory=list)
    skew_angle: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


class PreprocessingPipeline:
    """Configurable document image preprocessing pipeline.

    Orchestrates the full preprocessing chain:
    1. Grayscale conversion
    2. Noise reduction
    3. Binarization
    4. Skew detection and correction
    5. Text line segmentation
    6. Height normalization

    Args:
        cfg: Configuration dict or OmegaConf DictConfig with preprocessing settings.
    """

    def __init__(self, cfg: Optional[DictConfig | dict] = None):
        self.cfg = cfg or {}

        # Extract config values with defaults
        preproc = self.cfg.get("preprocessing", {}) if isinstance(self.cfg, dict) else \
            self.cfg.get("preprocessing", {})

        self.target_height = preproc.get("target_height", 64)
        self.max_width = preproc.get("max_width", 800)

        # Binarization config
        bin_cfg = preproc.get("binarization", {})
        self.bin_method = bin_cfg.get("method", "otsu")
        self.bin_kwargs: dict[str, Any] = {}
        if self.bin_method == "sauvola":
            self.bin_kwargs["window_size"] = bin_cfg.get("sauvola_window_size", 25)
            self.bin_kwargs["k"] = bin_cfg.get("sauvola_k", 0.2)

        # Denoise config
        denoise_cfg = preproc.get("denoise", {})
        self.denoise_enabled = denoise_cfg.get("enabled", True)
        self.gaussian_kernel = denoise_cfg.get("gaussian_kernel", 3)
        self.median_kernel = denoise_cfg.get("median_kernel", 3)

        # Deskew config
        deskew_cfg = preproc.get("deskew", {})
        self.deskew_enabled = deskew_cfg.get("enabled", True)
        self.max_angle = deskew_cfg.get("max_angle", 15.0)

        # Normalization config
        norm_cfg = preproc.get("normalize", {})
        self.norm_height = norm_cfg.get("height", 64)
        self.norm_padding = norm_cfg.get("padding", 16)
        self.keep_aspect_ratio = norm_cfg.get("keep_aspect_ratio", True)

        # Segmentation config
        seg_cfg = self.cfg.get("segmentation", {}) if isinstance(self.cfg, dict) else \
            self.cfg.get("segmentation", {})
        self.seg_method = seg_cfg.get("method", "projection")
        self.min_line_height = seg_cfg.get("min_line_height", 20)
        self.seg_threshold = seg_cfg.get("projection_threshold", 0.05)

    def to_grayscale(self, image: NDArray[np.uint8]) -> NDArray[np.uint8]:
        """Convert image to grayscale if needed."""
        if len(image.shape) == 3 and image.shape[2] == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        elif len(image.shape) == 3 and image.shape[2] == 4:
            return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        return image

    def process_document(
        self,
        image: NDArray[np.uint8],
        segment: bool = True,
        normalize: bool = True,
    ) -> PreprocessingResult:
        """Run the full preprocessing pipeline on a document image.

        Args:
            image: Input document image (color or grayscale).
            segment: Whether to segment into text lines.
            normalize: Whether to normalize line images.

        Returns:
            PreprocessingResult with processed image and extracted lines.
        """
        original = image.copy()
        metadata: dict[str, Any] = {
            "original_shape": image.shape,
        }

        # Step 1: Convert to grayscale
        gray = self.to_grayscale(image)
        metadata["grayscale"] = True

        # Step 2: Denoise
        if self.denoise_enabled:
            gray = denoise(
                gray,
                gaussian_kernel=self.gaussian_kernel,
                median_kernel=self.median_kernel,
            )
            metadata["denoised"] = True

        # Step 3: Binarize
        binary = binarize(gray, method=self.bin_method, **self.bin_kwargs)
        metadata["binarization_method"] = self.bin_method

        # Step 4: Deskew
        skew_angle = 0.0
        if self.deskew_enabled:
            binary, skew_angle = deskew(binary, max_angle=self.max_angle)
            metadata["skew_angle"] = skew_angle

        # Step 5: Segment text lines
        lines: list[TextLine] = []
        if segment:
            lines = segment_lines(
                binary,
                method=self.seg_method,
                threshold=self.seg_threshold,
                min_line_height=self.min_line_height,
            )
            metadata["num_lines"] = len(lines)

            # Step 6: Normalize each line image
            if normalize:
                for i, line in enumerate(lines):
                    lines[i] = TextLine(
                        image=normalize_image(
                            line.image,
                            target_height=self.norm_height,
                            padding=self.norm_padding,
                            keep_aspect_ratio=self.keep_aspect_ratio,
                            max_width=self.max_width,
                        ),
                        x=line.x,
                        y=line.y,
                        width=line.width,
                        height=line.height,
                        line_index=line.line_index,
                    )

        return PreprocessingResult(
            original=original,
            processed=binary,
            lines=lines,
            skew_angle=skew_angle,
            metadata=metadata,
        )

    def process_line(
        self,
        image: NDArray[np.uint8],
    ) -> NDArray[np.uint8]:
        """Preprocess a single text line image (no segmentation).

        Args:
            image: Input text line image.

        Returns:
            Preprocessed and normalized line image.
        """
        gray = self.to_grayscale(image)

        if self.denoise_enabled:
            gray = denoise(
                gray,
                gaussian_kernel=self.gaussian_kernel,
                median_kernel=self.median_kernel,
            )

        binary = binarize(gray, method=self.bin_method, **self.bin_kwargs)

        normalized = normalize_image(
            binary,
            target_height=self.norm_height,
            padding=self.norm_padding,
            keep_aspect_ratio=self.keep_aspect_ratio,
            max_width=self.max_width,
        )

        return normalized
