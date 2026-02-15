"""Model definitions for handwriting recognition."""

from src.models.crnn import CRNN
from src.models.trocr import TrOCRModel

__all__ = ["CRNN", "TrOCRModel"]
