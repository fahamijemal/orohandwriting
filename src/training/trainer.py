"""Unified training loop for CRNN and TrOCR models.

Supports mixed precision training, gradient accumulation, callbacks,
and configurable LR scheduling.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.alphabet import QubeeAlphabet, get_alphabet
from src.evaluation.metrics import compute_cer, compute_wer
from src.training.callbacks import Callback, EarlyStopping
from src.training.schedulers import create_scheduler

logger = logging.getLogger(__name__)


class Trainer:
    """Unified trainer for handwriting recognition models.

    Handles the full training loop with support for:
    - CRNN (CTC loss) and TrOCR (cross-entropy loss) models
    - Mixed precision training (AMP)
    - Gradient accumulation
    - Configurable callbacks (checkpointing, early stopping, logging)
    - Learning rate scheduling with warmup

    Args:
        model: The model to train (CRNN or TrOCR).
        cfg: Training configuration.
        train_loader: Training data loader.
        val_loader: Validation data loader.
        alphabet: Qubee alphabet for decoding predictions.
        callbacks: List of Callback instances.
        device: Device to train on.
    """

    def __init__(
        self,
        model: nn.Module,
        cfg: DictConfig | dict,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        alphabet: Optional[QubeeAlphabet] = None,
        callbacks: Optional[list[Callback]] = None,
        device: Optional[str] = None,
    ):
        self.cfg = cfg
        self.alphabet = alphabet or get_alphabet()
        self.callbacks = callbacks or []
        self.train_loader = train_loader
        self.val_loader = val_loader

        # Resolve device
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        # Move model to device
        self.model = model.to(self.device)

        # Determine model type
        model_cfg = cfg.get("model", {})
        self.model_name = model_cfg.get("name", "crnn")
        self.is_ctc = self.model_name == "crnn"

        # Training config
        train_cfg = cfg.get("training", {})
        self.epochs = train_cfg.get("epochs", 100)
        self.lr = train_cfg.get("lr", 0.001)
        self.weight_decay = train_cfg.get("weight_decay", 0.0001)
        self.grad_clip = train_cfg.get("grad_clip", 5.0)
        self.grad_accumulation_steps = train_cfg.get("grad_accumulation_steps", 1)
        self.use_amp = train_cfg.get("mixed_precision", True) and self.device.type == "cuda"

        # Optimizer
        optimizer_name = train_cfg.get("optimizer", "adam")
        self.optimizer = self._create_optimizer(optimizer_name)

        # Scheduler
        sched_cfg = train_cfg.get("scheduler", {})
        self.scheduler = create_scheduler(
            self.optimizer,
            name=sched_cfg.get("name", "cosine"),
            total_epochs=self.epochs,
            warmup_epochs=sched_cfg.get("warmup_epochs", 5),
            min_lr=sched_cfg.get("min_lr", 1e-6),
            steps_per_epoch=len(train_loader),
        )

        # Loss function
        if self.is_ctc:
            self.criterion = nn.CTCLoss(blank=self.alphabet.blank_idx, zero_infinity=True)
        else:
            self.criterion = None  # TrOCR computes loss internally

        # AMP scaler
        self.scaler = torch.amp.GradScaler("cuda") if self.use_amp else None

        # Tracking
        self.global_step = 0
        self.current_epoch = 0

    def _create_optimizer(self, name: str) -> torch.optim.Optimizer:
        """Create optimizer from config."""
        params = self.model.parameters()

        if name == "adam":
            return torch.optim.Adam(
                params, lr=self.lr, weight_decay=self.weight_decay
            )
        elif name == "adamw":
            return torch.optim.AdamW(
                params, lr=self.lr, weight_decay=self.weight_decay
            )
        elif name == "sgd":
            return torch.optim.SGD(
                params, lr=self.lr, weight_decay=self.weight_decay, momentum=0.9
            )
        else:
            raise ValueError(f"Unknown optimizer '{name}'")

    def train(self) -> dict[str, Any]:
        """Run the full training loop.

        Returns:
            Dictionary with training history and final metrics.
        """
        logger.info(f"Starting training for {self.epochs} epochs on {self.device}")
        logger.info(f"Model: {self.model_name}, AMP: {self.use_amp}")

        for cb in self.callbacks:
            cb.on_train_start(self)

        history: list[dict[str, float]] = []

        for epoch in range(self.epochs):
            self.current_epoch = epoch

            for cb in self.callbacks:
                cb.on_epoch_start(self, epoch)

            # Training phase
            train_metrics = self._train_epoch(epoch)

            # Validation phase
            val_metrics = {}
            if self.val_loader is not None:
                val_metrics = self._validate(epoch)
                for cb in self.callbacks:
                    cb.on_validation_end(self, val_metrics)

            # Combine metrics
            all_metrics = {**train_metrics, **val_metrics}
            history.append(all_metrics)

            # Step scheduler
            if self.scheduler is not None:
                from torch.optim.lr_scheduler import ReduceLROnPlateau

                if isinstance(self.scheduler, ReduceLROnPlateau):
                    metric_value = val_metrics.get("val_cer", train_metrics.get("train_loss", 0))
                    self.scheduler.step(metric_value)
                else:
                    self.scheduler.step()

            # Epoch callbacks
            for cb in self.callbacks:
                cb.on_epoch_end(self, epoch, all_metrics)

            # Log epoch summary
            lr = self.optimizer.param_groups[0]["lr"]
            summary = (
                f"Epoch {epoch + 1}/{self.epochs} | "
                f"LR: {lr:.6f} | "
                f"Train Loss: {train_metrics.get('train_loss', 0):.4f}"
            )
            if "val_cer" in val_metrics:
                summary += f" | Val CER: {val_metrics['val_cer']:.4f}"
            if "val_wer" in val_metrics:
                summary += f" | Val WER: {val_metrics['val_wer']:.4f}"
            logger.info(summary)

            # Check early stopping
            for cb in self.callbacks:
                if isinstance(cb, EarlyStopping) and cb.should_stop:
                    logger.info("Early stopping triggered.")
                    for cb2 in self.callbacks:
                        cb2.on_train_end(self)
                    return {"history": history, "stopped_epoch": epoch}

        for cb in self.callbacks:
            cb.on_train_end(self)

        return {"history": history}

    def _train_epoch(self, epoch: int) -> dict[str, float]:
        """Run one training epoch."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        pbar = tqdm(
            self.train_loader,
            desc=f"Epoch {epoch + 1}/{self.epochs} [Train]",
            leave=False,
        )

        self.optimizer.zero_grad()

        for batch_idx, batch in enumerate(pbar):
            for cb in self.callbacks:
                cb.on_batch_start(self, batch_idx)

            loss = self._train_step(batch, batch_idx)

            total_loss += loss
            num_batches += 1
            self.global_step += 1

            pbar.set_postfix({"loss": f"{loss:.4f}"})

            for cb in self.callbacks:
                cb.on_batch_end(self, batch_idx, loss, {})

        avg_loss = total_loss / max(num_batches, 1)
        return {"train_loss": avg_loss}

    def _train_step(self, batch: dict[str, Any], batch_idx: int) -> float:
        """Execute a single training step."""
        if self.is_ctc:
            return self._ctc_train_step(batch, batch_idx)
        else:
            return self._trocr_train_step(batch, batch_idx)

    def _ctc_train_step(self, batch: dict[str, Any], batch_idx: int) -> float:
        """CTC training step for CRNN."""
        images = batch["images"].to(self.device)
        targets = batch["targets"].to(self.device)
        target_lengths = batch["target_lengths"].to(self.device)

        with torch.amp.autocast("cuda", enabled=self.use_amp):
            log_probs = self.model(images)  # (T, B, C)
            T = log_probs.size(0)
            input_lengths = torch.full(
                (images.size(0),), T, dtype=torch.long, device=self.device
            )

            loss = self.criterion(log_probs, targets, input_lengths, target_lengths)
            loss = loss / self.grad_accumulation_steps

        if self.scaler:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()

        # Gradient accumulation step
        if (batch_idx + 1) % self.grad_accumulation_steps == 0:
            if self.scaler:
                self.scaler.unscale_(self.optimizer)
                if self.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.grad_clip
                    )
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                if self.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.grad_clip
                    )
                self.optimizer.step()
            self.optimizer.zero_grad()

        return loss.item() * self.grad_accumulation_steps

    def _trocr_train_step(self, batch: dict[str, Any], batch_idx: int) -> float:
        """TrOCR training step."""
        images = batch["images"].to(self.device)
        targets = batch["targets"].to(self.device)

        # TrOCR expects 3-channel images
        if images.shape[1] == 1:
            images = images.repeat(1, 3, 1, 1)

        with torch.amp.autocast("cuda", enabled=self.use_amp):
            outputs = self.model(pixel_values=images, labels=targets)
            loss = outputs.loss / self.grad_accumulation_steps

        if self.scaler:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()

        if (batch_idx + 1) % self.grad_accumulation_steps == 0:
            if self.scaler:
                self.scaler.unscale_(self.optimizer)
                if self.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.grad_clip
                    )
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                if self.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.grad_clip
                    )
                self.optimizer.step()
            self.optimizer.zero_grad()

        return loss.item() * self.grad_accumulation_steps

    @torch.no_grad()
    def _validate(self, epoch: int) -> dict[str, float]:
        """Run validation and compute metrics."""
        self.model.eval()
        total_loss = 0.0
        all_predictions: list[str] = []
        all_references: list[str] = []
        num_batches = 0

        pbar = tqdm(
            self.val_loader,
            desc=f"Epoch {epoch + 1}/{self.epochs} [Val]",
            leave=False,
        )

        for batch in pbar:
            if self.is_ctc:
                loss, predictions = self._ctc_validate_step(batch)
            else:
                loss, predictions = self._trocr_validate_step(batch)

            total_loss += loss
            num_batches += 1
            all_predictions.extend(predictions)
            all_references.extend(batch["texts"])

        avg_loss = total_loss / max(num_batches, 1)

        # Compute metrics
        cer = compute_cer(all_predictions, all_references)
        wer = compute_wer(all_predictions, all_references)

        return {
            "val_loss": avg_loss,
            "val_cer": cer,
            "val_wer": wer,
        }

    def _ctc_validate_step(
        self, batch: dict[str, Any]
    ) -> tuple[float, list[str]]:
        """CTC validation step."""
        images = batch["images"].to(self.device)
        targets = batch["targets"].to(self.device)
        target_lengths = batch["target_lengths"].to(self.device)

        log_probs = self.model(images)
        T = log_probs.size(0)
        input_lengths = torch.full(
            (images.size(0),), T, dtype=torch.long, device=self.device
        )

        loss = self.criterion(log_probs, targets, input_lengths, target_lengths)

        # Greedy decode
        _, max_indices = log_probs.max(dim=2)  # (T, B)
        predictions = []
        for b in range(max_indices.size(1)):
            indices = max_indices[:, b].cpu().tolist()
            text = self.alphabet.ctc_decode(indices)
            predictions.append(text)

        return loss.item(), predictions

    def _trocr_validate_step(
        self, batch: dict[str, Any]
    ) -> tuple[float, list[str]]:
        """TrOCR validation step."""
        images = batch["images"].to(self.device)
        targets = batch["targets"].to(self.device)

        if images.shape[1] == 1:
            images = images.repeat(1, 3, 1, 1)

        outputs = self.model(pixel_values=images, labels=targets)
        loss = outputs.loss

        # Generate predictions
        predictions = self.model.generate(images)

        return loss.item(), predictions

    def load_checkpoint(self, path: str | Path) -> None:
        """Load a training checkpoint.

        Args:
            path: Path to checkpoint file.
        """
        checkpoint = torch.load(path, map_location=self.device)

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        if "scheduler_state_dict" in checkpoint and self.scheduler is not None:
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        if "scaler_state_dict" in checkpoint and self.scaler is not None:
            self.scaler.load_state_dict(checkpoint["scaler_state_dict"])

        self.current_epoch = checkpoint.get("epoch", 0)
        logger.info(f"Loaded checkpoint from {path} (epoch {self.current_epoch})")
