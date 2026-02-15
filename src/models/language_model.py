"""Language model for post-processing OCR output.

Provides n-gram language model integration and dictionary-based spell
checking to improve recognition accuracy.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


class NgramLanguageModel:
    """N-gram language model wrapper using KenLM.

    Scores text sequences to help disambiguate OCR predictions.
    Falls back gracefully when KenLM is not installed.

    Args:
        model_path: Path to ARPA or binary KenLM model file.
    """

    def __init__(self, model_path: Optional[str | Path] = None):
        self._model = None
        self.model_path = model_path

        if model_path and Path(model_path).exists():
            self._load_model(model_path)

    def _load_model(self, path: str | Path) -> None:
        """Load KenLM model."""
        try:
            import kenlm

            self._model = kenlm.Model(str(path))
            logger.info(f"Loaded KenLM model from {path} (order={self._model.order})")
        except ImportError:
            logger.warning(
                "KenLM not installed. Language model scoring disabled. "
                "Install with: pip install kenlm"
            )
        except Exception as e:
            logger.warning(f"Failed to load KenLM model: {e}")

    @property
    def is_available(self) -> bool:
        """Check if the language model is loaded and ready."""
        return self._model is not None

    def score(self, text: str) -> float:
        """Score a text sequence using the language model.

        Args:
            text: Input text to score.

        Returns:
            Log probability of the text. Returns 0.0 if model not available.
        """
        if not self.is_available:
            return 0.0
        return self._model.score(text, bos=True, eos=True)

    def score_words(self, text: str) -> list[tuple[str, float]]:
        """Score each word in the text individually.

        Args:
            text: Input text.

        Returns:
            List of (word, log_prob) tuples.
        """
        if not self.is_available:
            return [(w, 0.0) for w in text.split()]

        word_scores = []
        for prob, length, oov in self._model.full_scores(text, bos=True, eos=True):
            # length is the n-gram order used
            word_scores.append((str(length), float(prob)))

        return word_scores


class SpellChecker:
    """Dictionary-based spell checker for Afaan Oromo.

    Uses SymSpell for fast approximate string matching to correct
    OCR errors.

    Args:
        dictionary_path: Path to word frequency dictionary file.
        max_edit_distance: Maximum edit distance for corrections.
    """

    def __init__(
        self,
        dictionary_path: Optional[str | Path] = None,
        max_edit_distance: int = 2,
    ):
        self._checker = None
        self.max_edit_distance = max_edit_distance

        if dictionary_path and Path(dictionary_path).exists():
            self._load_dictionary(dictionary_path)

    def _load_dictionary(self, path: str | Path) -> None:
        """Load spell checking dictionary."""
        try:
            from symspellpy import SymSpell, Verbosity

            self._checker = SymSpell(max_dictionary_edit_distance=self.max_edit_distance)
            self._checker.load_dictionary(
                str(path),
                term_index=0,
                count_index=1,
                separator=" ",
            )
            logger.info(f"Loaded spell checking dictionary from {path}")
        except ImportError:
            logger.warning(
                "SymSpellPy not installed. Spell checking disabled. "
                "Install with: pip install symspellpy"
            )
        except Exception as e:
            logger.warning(f"Failed to load dictionary: {e}")

    @property
    def is_available(self) -> bool:
        """Check if the spell checker is loaded."""
        return self._checker is not None

    def correct(self, word: str) -> str:
        """Correct a single word.

        Args:
            word: Input word.

        Returns:
            Corrected word (original if no correction found or checker unavailable).
        """
        if not self.is_available:
            return word

        from symspellpy import Verbosity

        suggestions = self._checker.lookup(
            word,
            Verbosity.CLOSEST,
            max_edit_distance=self.max_edit_distance,
        )

        if suggestions:
            return suggestions[0].term
        return word

    def correct_text(self, text: str) -> str:
        """Correct all words in a text.

        Args:
            text: Input text string.

        Returns:
            Text with corrected words.
        """
        if not self.is_available:
            return text

        words = text.split()
        corrected = [self.correct(w) for w in words]
        return " ".join(corrected)

    def get_suggestions(
        self,
        word: str,
        max_suggestions: int = 5,
    ) -> list[tuple[str, int, float]]:
        """Get spelling suggestions for a word.

        Args:
            word: Input word.
            max_suggestions: Maximum number of suggestions.

        Returns:
            List of (suggested_word, edit_distance, frequency) tuples.
        """
        if not self.is_available:
            return []

        from symspellpy import Verbosity

        suggestions = self._checker.lookup(
            word,
            Verbosity.ALL,
            max_edit_distance=self.max_edit_distance,
        )

        return [
            (s.term, s.distance, s.count)
            for s in suggestions[:max_suggestions]
        ]
