"""TrOCR (Transformer-based OCR) wrapper for handwriting recognition.

Uses Microsoft's TrOCR model (VisionEncoderDecoderModel) from HuggingFace,
fine-tuned for Afaan Oromo handwriting recognition.

TrOCR combines a vision transformer encoder (BEiT/DeiT) with a text
transformer decoder (RoBERTa) for end-to-end image-to-text recognition.
"""

from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn as nn
from omegaconf import DictConfig


class TrOCRModel(nn.Module):
    """TrOCR model wrapper for Afaan Oromo handwriting recognition.

    Wraps HuggingFace's VisionEncoderDecoderModel with Qubee alphabet
    support, configurable fine-tuning strategy, and inference methods.

    Args:
        cfg: Model configuration with TrOCR-specific settings.
        num_classes: Number of output classes (for custom tokenizer mapping).
    """

    def __init__(
        self,
        cfg: Optional[DictConfig | dict] = None,
        num_classes: Optional[int] = None,
    ):
        super().__init__()
        cfg = cfg or {}
        model_cfg = cfg.get("model", cfg)

        self.pretrained_name = model_cfg.get("pretrained", "microsoft/trocr-base-handwritten")
        self.max_length = model_cfg.get("max_length", 128)
        self.freeze_encoder_epochs = model_cfg.get("freeze_encoder_epochs", 5)
        self.encoder_lr_factor = model_cfg.get("encoder_lr_factor", 0.1)

        self._model = None
        self._processor = None
        self._is_loaded = False

    def load_pretrained(self) -> None:
        """Load the pretrained TrOCR model and processor.

        Lazy loading to avoid downloading weights at import time.
        """
        if self._is_loaded:
            return

        from transformers import (
            TrOCRProcessor,
            VisionEncoderDecoderModel,
        )

        self._processor = TrOCRProcessor.from_pretrained(self.pretrained_name)
        self._model = VisionEncoderDecoderModel.from_pretrained(self.pretrained_name)

        # Configure generation settings
        self._model.config.decoder_start_token_id = self._processor.tokenizer.cls_token_id
        self._model.config.pad_token_id = self._processor.tokenizer.pad_token_id
        self._model.config.eos_token_id = self._processor.tokenizer.sep_token_id
        self._model.config.max_length = self.max_length

        self._is_loaded = True

    @property
    def model(self):
        """Get the underlying HuggingFace model."""
        if not self._is_loaded:
            self.load_pretrained()
        return self._model

    @property
    def processor(self):
        """Get the TrOCR processor."""
        if not self._is_loaded:
            self.load_pretrained()
        return self._processor

    def freeze_encoder(self) -> None:
        """Freeze the vision encoder parameters for initial training."""
        if not self._is_loaded:
            self.load_pretrained()
        for param in self._model.encoder.parameters():
            param.requires_grad = False

    def unfreeze_encoder(self) -> None:
        """Unfreeze the vision encoder parameters."""
        if not self._is_loaded:
            self.load_pretrained()
        for param in self._model.encoder.parameters():
            param.requires_grad = True

    def get_param_groups(self, base_lr: float) -> list[dict[str, Any]]:
        """Get parameter groups with differential learning rates.

        Encoder uses a lower LR than decoder when both are trainable.

        Args:
            base_lr: Base learning rate for the decoder.

        Returns:
            List of parameter group dicts for optimizer.
        """
        if not self._is_loaded:
            self.load_pretrained()

        encoder_params = list(self._model.encoder.parameters())
        decoder_params = list(self._model.decoder.parameters())

        return [
            {"params": encoder_params, "lr": base_lr * self.encoder_lr_factor},
            {"params": decoder_params, "lr": base_lr},
        ]

    def forward(
        self,
        pixel_values: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> Any:
        """Forward pass for training.

        Args:
            pixel_values: Preprocessed images (B, 3, 384, 384).
            labels: Target token IDs (B, seq_len) for teacher forcing.

        Returns:
            HuggingFace model output with loss and logits.
        """
        if not self._is_loaded:
            self.load_pretrained()

        return self._model(pixel_values=pixel_values, labels=labels)

    def generate(
        self,
        pixel_values: torch.Tensor,
        num_beams: int = 5,
        max_length: Optional[int] = None,
        length_penalty: float = 1.0,
    ) -> list[str]:
        """Generate text from images using beam search.

        Args:
            pixel_values: Preprocessed images (B, 3, 384, 384).
            num_beams: Number of beams for beam search.
            max_length: Maximum generation length.
            length_penalty: Length penalty for beam search.

        Returns:
            List of decoded text strings.
        """
        if not self._is_loaded:
            self.load_pretrained()

        max_length = max_length or self.max_length

        generated_ids = self._model.generate(
            pixel_values,
            num_beams=num_beams,
            max_length=max_length,
            length_penalty=length_penalty,
        )

        # Decode generated IDs to text
        texts = self._processor.batch_decode(generated_ids, skip_special_tokens=True)
        return texts

    def preprocess_images(
        self,
        images: list,
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        """Preprocess images using TrOCR's built-in processor.

        Args:
            images: List of PIL Images or numpy arrays.
            return_tensors: Return format ('pt' for PyTorch tensors).

        Returns:
            Dictionary with 'pixel_values' tensor.
        """
        if not self._is_loaded:
            self.load_pretrained()

        return self._processor(images=images, return_tensors=return_tensors)

    def tokenize_text(self, texts: list[str]) -> dict[str, torch.Tensor]:
        """Tokenize text labels for training.

        Args:
            texts: List of text strings.

        Returns:
            Dictionary with 'input_ids' and 'attention_mask' tensors.
        """
        if not self._is_loaded:
            self.load_pretrained()

        return self._processor.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

    def save(self, path: str) -> None:
        """Save model and processor to directory.

        Args:
            path: Output directory path.
        """
        if not self._is_loaded:
            return
        self._model.save_pretrained(path)
        self._processor.save_pretrained(path)

    def load(self, path: str) -> None:
        """Load model and processor from directory.

        Args:
            path: Directory containing saved model.
        """
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        self._model = VisionEncoderDecoderModel.from_pretrained(path)
        self._processor = TrOCRProcessor.from_pretrained(path)
        self._is_loaded = True
