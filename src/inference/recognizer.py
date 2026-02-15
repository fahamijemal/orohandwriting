"""End-to-end handwriting recognition pipeline.

Orchestrates preprocessing, model inference, CTC decoding, and
post-processing into a single callable interface.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import torch
from numpy.typing import NDArray
from omegaconf import DictConfig

from src.alphabet import QubeeAlphabet, get_alphabet
from src.inference.ctc_decoder import beam_search_decode, greedy_decode
from src.inference.postprocess import PostProcessor, RecognitionLine
from src.preprocessing.pipeline import PreprocessingPipeline

logger = logging.getLogger(__name__)


@dataclass
class RecognitionResult:
    """Complete recognition result for a document image."""

    lines: list[RecognitionLine] = field(default_factory=list)
    full_text: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def num_lines(self) -> int:
        return len(self.lines)

    @property
    def average_confidence(self) -> float:
        if not self.lines:
            return 0.0
        return sum(line.confidence for line in self.lines) / len(self.lines)


class Recognizer:
    """End-to-end handwriting recognition pipeline.

    Chains together:
    1. Image preprocessing (binarization, deskew, segmentation)
    2. Model inference (CRNN or TrOCR)
    3. CTC decoding (greedy or beam search)
    4. Post-processing (LM rescoring, spell checking)

    Args:
        model: Trained recognition model (CRNN or TrOCR).
        cfg: Configuration dictionary.
        alphabet: Qubee alphabet instance.
        device: Device for inference.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        cfg: Optional[DictConfig | dict] = None,
        alphabet: Optional[QubeeAlphabet] = None,
        device: Optional[str] = None,
    ):
        cfg = cfg or {}
        self.cfg = cfg
        self.alphabet = alphabet or get_alphabet()

        # Resolve device
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        # Model
        self.model = model.to(self.device)
        self.model.eval()

        # Determine model type
        model_cfg = cfg.get("model", {})
        self.model_name = model_cfg.get("name", "crnn")
        self.is_ctc = self.model_name == "crnn"

        # Preprocessing pipeline
        self.preprocessor = PreprocessingPipeline(cfg)

        # Inference config
        infer_cfg = cfg.get("inference", {})
        self.batch_size = infer_cfg.get("batch_size", 16)
        self.decoder_type = infer_cfg.get("decoder", "greedy")
        self.beam_width = infer_cfg.get("beam_width", 10)
        self.use_lm = infer_cfg.get("use_language_model", False)
        self.lm_weight = infer_cfg.get("lm_weight", 0.3)
        self.confidence_threshold = infer_cfg.get("confidence_threshold", 0.5)

        # Post-processor
        lm_cfg = cfg.get("language_model", {})
        self.postprocessor = PostProcessor(
            lm_model_path=lm_cfg.get("model_path"),
            dictionary_path=lm_cfg.get("dictionary_path"),
            lm_weight=self.lm_weight,
            confidence_threshold=self.confidence_threshold,
        )

    @torch.no_grad()
    def recognize_image(self, image: NDArray[np.uint8]) -> RecognitionResult:
        """Recognize text from a single document image.

        Args:
            image: Input document image (color or grayscale).

        Returns:
            RecognitionResult with recognized lines and full text.
        """
        # Preprocess: segment into lines
        preproc_result = self.preprocessor.process_document(image)

        if not preproc_result.lines:
            return RecognitionResult(
                metadata={"skew_angle": preproc_result.skew_angle}
            )

        # Recognize each line
        recognized_lines: list[RecognitionLine] = []

        # Process in batches
        line_images = [line.image for line in preproc_result.lines]

        for batch_start in range(0, len(line_images), self.batch_size):
            batch_imgs = line_images[batch_start : batch_start + self.batch_size]
            batch_results = self._recognize_batch(batch_imgs)

            for i, (text, confidence) in enumerate(batch_results):
                line_idx = batch_start + i
                orig_line = preproc_result.lines[line_idx]

                # Post-process
                pp_result = self.postprocessor.process(text, confidence)

                recognized_lines.append(
                    RecognitionLine(
                        text=pp_result.text,
                        confidence=pp_result.confidence,
                        raw_text=pp_result.original_text,
                        line_index=line_idx,
                        bbox=(orig_line.x, orig_line.y, orig_line.width, orig_line.height),
                    )
                )

        # Combine lines into full text
        full_text = "\n".join(line.text for line in recognized_lines)

        return RecognitionResult(
            lines=recognized_lines,
            full_text=full_text,
            metadata={
                "skew_angle": preproc_result.skew_angle,
                "num_lines": len(recognized_lines),
                "avg_confidence": sum(l.confidence for l in recognized_lines)
                / max(len(recognized_lines), 1),
            },
        )

    def recognize_file(self, image_path: str | Path) -> RecognitionResult:
        """Recognize text from an image file.

        Args:
            image_path: Path to the document image.

        Returns:
            RecognitionResult.
        """
        image = cv2.imread(str(image_path))
        if image is None:
            logger.error(f"Failed to load image: {image_path}")
            return RecognitionResult(metadata={"error": f"Failed to load: {image_path}"})

        result = self.recognize_image(image)
        result.metadata["source_file"] = str(image_path)
        return result

    def recognize_line(
        self,
        image: NDArray[np.uint8],
    ) -> tuple[str, float]:
        """Recognize text from a single pre-segmented text line image.

        Args:
            image: Text line image.

        Returns:
            Tuple of (recognized_text, confidence).
        """
        results = self._recognize_batch([image])
        if results:
            return results[0]
        return "", 0.0

    def _recognize_batch(
        self,
        images: list[NDArray[np.uint8]],
    ) -> list[tuple[str, float]]:
        """Recognize a batch of text line images.

        Args:
            images: List of preprocessed text line images.

        Returns:
            List of (text, confidence) tuples.
        """
        if self.is_ctc:
            return self._crnn_recognize(images)
        else:
            return self._trocr_recognize(images)

    def _crnn_recognize(
        self,
        images: list[NDArray[np.uint8]],
    ) -> list[tuple[str, float]]:
        """CRNN recognition with CTC decoding."""
        # Prepare batch tensor
        tensors = []
        max_w = 0
        for img in images:
            if len(img.shape) == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            t = torch.from_numpy(img).float() / 255.0
            if t.dim() == 2:
                t = t.unsqueeze(0)  # (1, H, W)
            max_w = max(max_w, t.shape[-1])
            tensors.append(t)

        # Pad to same width
        padded = []
        for t in tensors:
            pad_w = max_w - t.shape[-1]
            if pad_w > 0:
                padding = torch.ones(t.shape[0], t.shape[1], pad_w)
                t = torch.cat([t, padding], dim=-1)
            padded.append(t)

        batch = torch.stack(padded).to(self.device)  # (B, 1, H, W)

        # Forward pass
        log_probs = self.model(batch)  # (T, B, C)

        # Decode
        results: list[tuple[str, float]] = []

        if self.decoder_type == "beam_search":
            beam_results = beam_search_decode(
                log_probs,
                alphabet=self.alphabet,
                beam_width=self.beam_width,
                lm_scorer=self.postprocessor.language_model
                if self.use_lm
                else None,
                lm_weight=self.lm_weight,
            )
            for beams in beam_results:
                if beams:
                    text, score = beams[0]
                    confidence = min(1.0, max(0.0, (score + 50) / 50))
                    results.append((text, confidence))
                else:
                    results.append(("", 0.0))
        else:
            # Greedy decode
            texts = greedy_decode(log_probs, alphabet=self.alphabet)
            # Compute confidence from probabilities
            max_probs, _ = log_probs.max(dim=2)  # (T, B)
            for b, text in enumerate(texts):
                avg_conf = torch.exp(max_probs[:, b]).mean().item()
                results.append((text, avg_conf))

        return results

    def _trocr_recognize(
        self,
        images: list[NDArray[np.uint8]],
    ) -> list[tuple[str, float]]:
        """TrOCR recognition."""
        from PIL import Image as PILImage

        # Convert to PIL images for TrOCR processor
        pil_images = []
        for img in images:
            if len(img.shape) == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            elif img.shape[2] == 1:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            else:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            pil_images.append(PILImage.fromarray(img))

        # Use TrOCR model's generate method
        texts = self.model.generate(
            self.model.preprocess_images(pil_images)["pixel_values"].to(self.device)
        )

        # TrOCR doesn't directly give confidence; use 0.8 as default
        return [(text, 0.8) for text in texts]
