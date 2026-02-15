"""Qubee (Afaan Oromo) alphabet definition and text encoding/decoding.

The Qubee script is a Latin-based alphabet adopted in 1991 for writing Afaan Oromo.
It consists of 26 basic Latin letters plus 7 digraphs (CH, DH, NY, PH, SH, TS, ZH).

This module provides:
- Complete character set definition with special tokens
- Text-to-index encoding for model input
- Index-to-text decoding for model output
- CTC blank token handling
"""

from __future__ import annotations

from typing import Optional


# --- Qubee Character Set ---

# Basic Latin letters used in Qubee (lowercase)
BASIC_LETTERS = list("abcdefghijklmnopqrstuvwxyz")

# Digraphs representing single phonemes in Afaan Oromo
DIGRAPHS = ["ch", "dh", "ny", "ph", "sh", "ts", "zh"]

# Digits
DIGITS = list("0123456789")

# Common punctuation found in educational documents
PUNCTUATION = list(".,;:!?'-/()")

# Special tokens
BLANK_TOKEN = "<blank>"   # CTC blank
PAD_TOKEN = "<pad>"       # Padding
SOS_TOKEN = "<sos>"       # Start of sequence (for TrOCR)
EOS_TOKEN = "<eos>"       # End of sequence (for TrOCR)
UNK_TOKEN = "<unk>"       # Unknown character
SPACE_TOKEN = " "         # Space character

SPECIAL_TOKENS = [BLANK_TOKEN, PAD_TOKEN, SOS_TOKEN, EOS_TOKEN, UNK_TOKEN]


class QubeeAlphabet:
    """Qubee alphabet for encoding and decoding Afaan Oromo text.

    Handles the full character set including basic letters, digraphs,
    digits, punctuation, and special tokens needed for CTC and seq2seq models.

    Args:
        include_digits: Whether to include digits 0-9.
        include_punctuation: Whether to include common punctuation.
        case_sensitive: Whether to distinguish upper/lower case.
    """

    def __init__(
        self,
        include_digits: bool = True,
        include_punctuation: bool = True,
        case_sensitive: bool = False,
    ):
        self.include_digits = include_digits
        self.include_punctuation = include_punctuation
        self.case_sensitive = case_sensitive

        # Build the character list
        self._build_vocab()

    def _build_vocab(self) -> None:
        """Construct the vocabulary mapping."""
        chars: list[str] = []

        # Special tokens first (indices 0-4)
        chars.extend(SPECIAL_TOKENS)

        # Space
        chars.append(SPACE_TOKEN)

        # Basic letters
        chars.extend(BASIC_LETTERS)
        if self.case_sensitive:
            chars.extend([c.upper() for c in BASIC_LETTERS])

        # Digraphs
        chars.extend(DIGRAPHS)
        if self.case_sensitive:
            chars.extend([d.upper() for d in DIGRAPHS])
            chars.extend([d.capitalize() for d in DIGRAPHS])

        # Digits
        if self.include_digits:
            chars.extend(DIGITS)

        # Punctuation
        if self.include_punctuation:
            chars.extend(PUNCTUATION)

        # Store mappings
        self._chars = chars
        self._char_to_idx: dict[str, int] = {c: i for i, c in enumerate(chars)}
        self._idx_to_char: dict[int, str] = {i: c for i, c in enumerate(chars)}

    @property
    def blank_idx(self) -> int:
        """Index of the CTC blank token."""
        return self._char_to_idx[BLANK_TOKEN]

    @property
    def pad_idx(self) -> int:
        """Index of the padding token."""
        return self._char_to_idx[PAD_TOKEN]

    @property
    def sos_idx(self) -> int:
        """Index of the start-of-sequence token."""
        return self._char_to_idx[SOS_TOKEN]

    @property
    def eos_idx(self) -> int:
        """Index of the end-of-sequence token."""
        return self._char_to_idx[EOS_TOKEN]

    @property
    def unk_idx(self) -> int:
        """Index of the unknown token."""
        return self._char_to_idx[UNK_TOKEN]

    @property
    def space_idx(self) -> int:
        """Index of the space token."""
        return self._char_to_idx[SPACE_TOKEN]

    @property
    def num_classes(self) -> int:
        """Total number of classes (including special tokens)."""
        return len(self._chars)

    @property
    def num_classes_ctc(self) -> int:
        """Number of classes for CTC (blank is the last class by convention).

        Note: PyTorch CTC loss uses blank_label parameter, so we return
        total vocab size. The blank index is configurable.
        """
        return len(self._chars)

    @property
    def characters(self) -> list[str]:
        """List of all characters in vocabulary order."""
        return list(self._chars)

    def encode(self, text: str) -> list[int]:
        """Encode a text string to a list of character indices.

        Handles digraph detection: scans for two-character digraphs before
        falling back to single characters.

        Args:
            text: Input text string.

        Returns:
            List of integer indices.
        """
        if not self.case_sensitive:
            text = text.lower()

        indices: list[int] = []
        i = 0
        while i < len(text):
            # Try to match a digraph (2-character token)
            if i + 1 < len(text):
                digraph = text[i : i + 2]
                if digraph in self._char_to_idx:
                    # Ensure it's actually a digraph, not two separate letters
                    if digraph in DIGRAPHS or (
                        self.case_sensitive
                        and digraph.lower() in DIGRAPHS
                    ):
                        indices.append(self._char_to_idx[digraph])
                        i += 2
                        continue

            # Single character
            char = text[i]
            if char in self._char_to_idx:
                indices.append(self._char_to_idx[char])
            else:
                indices.append(self.unk_idx)
            i += 1

        return indices

    def decode(self, indices: list[int], remove_special: bool = True) -> str:
        """Decode a list of indices back to a text string.

        Args:
            indices: List of integer indices.
            remove_special: If True, remove special tokens from output.

        Returns:
            Decoded text string.
        """
        chars: list[str] = []
        special_indices = {
            self.blank_idx,
            self.pad_idx,
            self.sos_idx,
            self.eos_idx,
            self.unk_idx,
        }

        for idx in indices:
            if remove_special and idx in special_indices:
                continue
            if idx in self._idx_to_char:
                chars.append(self._idx_to_char[idx])
            # Skip unknown indices silently

        return "".join(chars)

    def ctc_decode(self, indices: list[int]) -> str:
        """Decode CTC output by collapsing repeats and removing blanks.

        Args:
            indices: Raw CTC output indices (may contain repeats and blanks).

        Returns:
            Decoded text string.
        """
        # Collapse consecutive duplicates
        collapsed: list[int] = []
        prev = -1
        for idx in indices:
            if idx != prev:
                collapsed.append(idx)
                prev = idx

        # Remove blanks and decode
        filtered = [idx for idx in collapsed if idx != self.blank_idx]
        return self.decode(filtered, remove_special=True)

    def get_char(self, idx: int) -> Optional[str]:
        """Get the character for a given index.

        Args:
            idx: Character index.

        Returns:
            Character string or None if index is out of range.
        """
        return self._idx_to_char.get(idx)

    def get_idx(self, char: str) -> Optional[int]:
        """Get the index for a given character.

        Args:
            char: Character string.

        Returns:
            Integer index or None if character is not in vocabulary.
        """
        if not self.case_sensitive:
            char = char.lower()
        return self._char_to_idx.get(char)

    def __len__(self) -> int:
        return len(self._chars)

    def __repr__(self) -> str:
        return (
            f"QubeeAlphabet(num_classes={self.num_classes}, "
            f"digits={self.include_digits}, "
            f"punctuation={self.include_punctuation}, "
            f"case_sensitive={self.case_sensitive})"
        )


# Default alphabet instance
_default_alphabet: Optional[QubeeAlphabet] = None


def get_alphabet(
    include_digits: bool = True,
    include_punctuation: bool = True,
    case_sensitive: bool = False,
) -> QubeeAlphabet:
    """Get or create a QubeeAlphabet instance.

    Args:
        include_digits: Whether to include digits 0-9.
        include_punctuation: Whether to include common punctuation.
        case_sensitive: Whether to distinguish upper/lower case.

    Returns:
        QubeeAlphabet instance.
    """
    global _default_alphabet
    if _default_alphabet is None or (
        _default_alphabet.include_digits != include_digits
        or _default_alphabet.include_punctuation != include_punctuation
        or _default_alphabet.case_sensitive != case_sensitive
    ):
        _default_alphabet = QubeeAlphabet(
            include_digits=include_digits,
            include_punctuation=include_punctuation,
            case_sensitive=case_sensitive,
        )
    return _default_alphabet
