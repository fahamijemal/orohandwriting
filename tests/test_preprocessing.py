"""Tests for the preprocessing pipeline modules."""

import numpy as np
import pytest

from src.preprocessing.binarize import binarize, otsu_binarize, sauvola_binarize
from src.preprocessing.denoise import denoise, gaussian_denoise, median_denoise
from src.preprocessing.deskew import correct_skew, detect_skew_hough, deskew
from src.preprocessing.normalize import normalize_image, pad_to_width, resize_to_height
from src.preprocessing.pipeline import PreprocessingPipeline
from src.preprocessing.segment import projection_segment, segment_lines


def _make_test_image(h: int = 128, w: int = 256, dtype=np.uint8) -> np.ndarray:
    """Create a test grayscale image with some text-like patterns."""
    img = np.full((h, w), 255, dtype=dtype)
    # Draw some horizontal dark lines (simulating text)
    for y in [30, 60, 90]:
        img[y : y + 10, 20 : w - 20] = 0
    return img


class TestBinarize:
    def test_otsu_basic(self):
        img = _make_test_image()
        result = otsu_binarize(img)
        assert result.shape == img.shape
        assert result.dtype == np.uint8
        assert set(np.unique(result)).issubset({0, 255})

    def test_sauvola_basic(self):
        img = _make_test_image()
        result = sauvola_binarize(img)
        assert result.shape == img.shape
        assert result.dtype == np.uint8

    def test_binarize_dispatcher(self):
        img = _make_test_image()
        for method in ("otsu", "sauvola", "adaptive"):
            result = binarize(img, method=method)
            assert result.shape == img.shape

    def test_binarize_invalid_method(self):
        img = _make_test_image()
        with pytest.raises(ValueError):
            binarize(img, method="nonexistent")

    def test_color_input(self):
        """Binarization should handle color images by converting to gray."""
        img = np.full((64, 128, 3), 200, dtype=np.uint8)
        img[20:40, 20:100, :] = 30
        result = otsu_binarize(img)
        assert len(result.shape) == 2


class TestDenoise:
    def test_gaussian(self):
        img = _make_test_image()
        result = gaussian_denoise(img, kernel_size=3)
        assert result.shape == img.shape

    def test_median(self):
        img = _make_test_image()
        result = median_denoise(img, kernel_size=3)
        assert result.shape == img.shape

    def test_denoise_pipeline(self):
        img = _make_test_image()
        result = denoise(img, gaussian_kernel=3, median_kernel=3)
        assert result.shape == img.shape


class TestDeskew:
    def test_detect_zero_skew(self):
        img = _make_test_image()
        angle = detect_skew_hough(img)
        assert isinstance(angle, float)

    def test_correct_skew(self):
        img = _make_test_image()
        corrected = correct_skew(img, angle=0.0)
        assert corrected.shape == img.shape

    def test_deskew_full(self):
        img = _make_test_image()
        corrected, angle = deskew(img)
        assert isinstance(angle, float)


class TestNormalize:
    def test_resize_to_height(self):
        img = _make_test_image(h=128, w=256)
        result = resize_to_height(img, target_height=64)
        assert result.shape[0] == 64

    def test_pad_to_width(self):
        img = _make_test_image(h=64, w=100)
        result = pad_to_width(img, target_width=200, pad_value=255)
        assert result.shape[1] == 200

    def test_pad_crop_wider(self):
        img = _make_test_image(h=64, w=300)
        result = pad_to_width(img, target_width=200)
        assert result.shape[1] == 200

    def test_normalize_image(self):
        img = _make_test_image(h=100, w=300)
        result = normalize_image(img, target_height=64, max_width=800)
        assert result.shape[0] == 64


class TestSegment:
    def test_projection_segment(self):
        img = _make_test_image()
        lines = projection_segment(img, threshold=0.05, min_line_height=5)
        assert isinstance(lines, list)

    def test_segment_lines_dispatcher(self):
        img = _make_test_image()
        lines = segment_lines(img, method="projection", threshold=0.05, min_line_height=5)
        assert isinstance(lines, list)


class TestPipeline:
    def test_pipeline_default(self):
        img = _make_test_image()
        pipeline = PreprocessingPipeline()
        result = pipeline.process_document(img)
        assert result.processed is not None
        assert result.original is not None

    def test_pipeline_no_segment(self):
        img = _make_test_image()
        pipeline = PreprocessingPipeline()
        result = pipeline.process_document(img, segment=False)
        assert len(result.lines) == 0

    def test_process_line(self):
        img = _make_test_image(h=40, w=200)
        pipeline = PreprocessingPipeline()
        result = pipeline.process_line(img)
        assert result is not None
