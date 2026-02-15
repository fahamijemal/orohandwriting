"""Post-processing for OCR output.

Applies language model rescoring, spell checking, and confidence
thresholding to improve final recognition results.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

from src.models.language_model import NgramLanguageModel, SpellChecker

logger = logging.getLogger(__name__)


@dataclass
class RecognitionLine:
    """A single recognized text line with metadata."""

    text: str
    confidence: float = 1.0
    raw_text: str = ""
    line_index: int = 0
    bbox: tuple[int, int, int, int] = (0, 0, 0, 0)  # x, y, w, h


@dataclass
class PostProcessingResult:
    """Result of post-processing a recognition output."""

    text: str
    original_text: str
    confidence: float
    corrections: list[dict[str, str]] = field(default_factory=list)


class PostProcessor:
    """Post-processing pipeline for OCR output.

    Applies:
    1. Language model rescoring for beam search candidates
    2. Dictionary-based spell checking
    3. Confidence score computation
    4. Low-confidence flagging

    Args:
        lm_model_path: Path to KenLM language model file.
        dictionary_path: Path to spell checking dictionary.
        lm_weight: Weight for language model scores.
        confidence_threshold: Minimum confidence to accept predictions.
    """

    def __init__(
        self,
        lm_model_path: Optional[str] = None,
        dictionary_path: Optional[str] = None,
        lm_weight: float = 0.3,
        confidence_threshold: float = 0.5,
    ):
        self.lm_weight = lm_weight
        self.confidence_threshold = confidence_threshold

        self.language_model = NgramLanguageModel(lm_model_path)
        self.spell_checker = SpellChecker(dictionary_path)

    def process(
        self,
        text: str,
        confidence: float = 1.0,
        beam_candidates: Optional[list[tuple[str, float]]] = None,
    ) -> PostProcessingResult:
        """Post-process a single recognition result.

        Args:
            text: Recognized text (best candidate).
            confidence: Recognition confidence score.
            beam_candidates: Optional beam search candidates with scores.

        Returns:
            Post-processed result with corrections.
        """
        original_text = text
        corrections: list[dict[str, str]] = []

        # Step 1: LM rescoring of beam candidates
        if beam_candidates and self.language_model.is_available:
            best_text, best_score = self._rescore_beams(beam_candidates)
            if best_text != text:
                corrections.append({
                    "type": "lm_rescore",
                    "from": text,
                    "to": best_text,
                })
                text = best_text
                confidence = min(1.0, max(0.0, (best_score + 100) / 100))

        # Step 2: Spell checking
        if self.spell_checker.is_available:
            corrected = self.spell_checker.correct_text(text)
            if corrected != text:
                corrections.append({
                    "type": "spell_check",
                    "from": text,
                    "to": corrected,
                })
                text = corrected

        # Step 3: Compute final confidence
        if self.language_model.is_available:
            lm_score = self.language_model.score(text)
            # Normalize LM score to [0, 1] range (heuristic)
            lm_confidence = min(1.0, max(0.0, (lm_score + 50) / 50))
            confidence = 0.7 * confidence + 0.3 * lm_confidence

        return PostProcessingResult(
            text=text,
            original_text=original_text,
            confidence=confidence,
            corrections=corrections,
        )

    def _rescore_beams(
        self,
        candidates: list[tuple[str, float]],
    ) -> tuple[str, float]:
        """Rescore beam search candidates using language model.

        Args:
            candidates: List of (text, acoustic_score) tuples.

        Returns:
            Best (text, combined_score) after rescoring.
        """
        best_text = candidates[0][0]
        best_score = float("-inf")

        for text, acoustic_score in candidates:
            lm_score = self.language_model.score(text)
            combined = acoustic_score + self.lm_weight * lm_score

            if combined > best_score:
                best_score = combined
                best_text = text

        return best_text, best_score

    def process_batch(
        self,
        texts: list[str],
        confidences: Optional[list[float]] = None,
    ) -> list[PostProcessingResult]:
        """Post-process a batch of recognition results.

        Args:
            texts: List of recognized text strings.
            confidences: Optional list of confidence scores.

        Returns:
            List of post-processed results.
        """
        if confidences is None:
            confidences = [1.0] * len(texts)

        return [
            self.process(text, conf) for text, conf in zip(texts, confidences)
        ]
