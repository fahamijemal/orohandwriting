"""FastAPI dependencies: model loading, shared state, and configuration."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import torch
from omegaconf import DictConfig

from src.alphabet import QubeeAlphabet, get_alphabet
from src.config import load_config
from src.inference.recognizer import Recognizer
from src.models.crnn import CRNN
from src.models.trocr import TrOCRModel

logger = logging.getLogger(__name__)


class ModelManager:
    """Manages loaded models and provides recognizer instances.

    Handles lazy loading of models and maintains a registry of
    available model checkpoints.

    Args:
        cfg: Application configuration.
    """

    def __init__(self, cfg: Optional[DictConfig | dict] = None):
        self.cfg = cfg or load_config()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.alphabet = get_alphabet(
            include_digits=self.cfg.get("alphabet", {}).get("include_digits", True),
            include_punctuation=self.cfg.get("alphabet", {}).get("include_punctuation", True),
            case_sensitive=self.cfg.get("alphabet", {}).get("case_sensitive", False),
        )

        self._models: dict[str, torch.nn.Module] = {}
        self._recognizers: dict[str, Recognizer] = {}

    def load_crnn(self, checkpoint_path: Optional[str] = None) -> None:
        """Load CRNN model from checkpoint.

        Args:
            checkpoint_path: Path to saved checkpoint. If None, creates
                           an uninitialized model.
        """
        model = CRNN(num_classes=self.alphabet.num_classes, cfg=self.cfg)

        if checkpoint_path and Path(checkpoint_path).exists():
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            model.load_state_dict(checkpoint["model_state_dict"])
            logger.info(f"Loaded CRNN checkpoint from {checkpoint_path}")
        else:
            logger.warning("CRNN loaded without checkpoint (random weights)")

        model.to(self.device)
        model.eval()
        self._models["crnn"] = model

        # Create recognizer with CRNN-specific config
        crnn_cfg = dict(self.cfg) if not isinstance(self.cfg, dict) else self.cfg
        crnn_cfg_copy = {**crnn_cfg, "model": {"name": "crnn"}}
        self._recognizers["crnn"] = Recognizer(
            model=model,
            cfg=crnn_cfg_copy,
            alphabet=self.alphabet,
            device=self.device,
        )

    def load_trocr(self, checkpoint_path: Optional[str] = None) -> None:
        """Load TrOCR model from checkpoint or pretrained.

        Args:
            checkpoint_path: Path to saved model directory.
        """
        model = TrOCRModel(cfg=self.cfg)

        if checkpoint_path and Path(checkpoint_path).exists():
            model.load(checkpoint_path)
        else:
            model.load_pretrained()

        self._models["trocr"] = model

        trocr_cfg = dict(self.cfg) if not isinstance(self.cfg, dict) else self.cfg
        trocr_cfg_copy = {**trocr_cfg, "model": {"name": "trocr"}}
        self._recognizers["trocr"] = Recognizer(
            model=model,
            cfg=trocr_cfg_copy,
            alphabet=self.alphabet,
            device=self.device,
        )

    def get_recognizer(self, model_name: str = "crnn") -> Optional[Recognizer]:
        """Get a recognizer instance for the specified model.

        Args:
            model_name: 'crnn' or 'trocr'.

        Returns:
            Recognizer instance or None if model not loaded.
        """
        return self._recognizers.get(model_name)

    @property
    def loaded_models(self) -> list[str]:
        """List of currently loaded model names."""
        return list(self._models.keys())

    def get_model_info(self, model_name: str) -> dict:
        """Get information about a loaded model."""
        if model_name not in self._models:
            return {"name": model_name, "loaded": False}

        model = self._models[model_name]
        num_params = sum(p.numel() for p in model.parameters()) if hasattr(model, "parameters") else None

        return {
            "name": model_name,
            "loaded": True,
            "parameters": num_params,
            "device": self.device,
        }


# Global model manager instance
_model_manager: Optional[ModelManager] = None


def get_model_manager() -> ModelManager:
    """Get or create the global ModelManager instance."""
    global _model_manager
    if _model_manager is None:
        _model_manager = ModelManager()
    return _model_manager


def init_model_manager(cfg: Optional[DictConfig | dict] = None) -> ModelManager:
    """Initialize the global ModelManager with configuration."""
    global _model_manager
    _model_manager = ModelManager(cfg)
    return _model_manager
