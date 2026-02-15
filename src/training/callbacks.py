"""Training callbacks for checkpointing, early stopping, and logging.

Provides modular callback classes that can be attached to the Trainer
to handle side effects during the training loop.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Optional

import torch

logger = logging.getLogger(__name__)


class Callback:
    """Base callback class. Override methods to add custom behavior."""

    def on_train_start(self, trainer: Any) -> None:
        pass

    def on_train_end(self, trainer: Any) -> None:
        pass

    def on_epoch_start(self, trainer: Any, epoch: int) -> None:
        pass

    def on_epoch_end(self, trainer: Any, epoch: int, metrics: dict[str, float]) -> None:
        pass

    def on_batch_start(self, trainer: Any, batch_idx: int) -> None:
        pass

    def on_batch_end(
        self, trainer: Any, batch_idx: int, loss: float, metrics: dict[str, float]
    ) -> None:
        pass

    def on_validation_end(self, trainer: Any, metrics: dict[str, float]) -> None:
        pass


class ModelCheckpoint(Callback):
    """Save model checkpoints during training.

    Saves the best model (by monitored metric) and optionally the
    latest model after each epoch.

    Args:
        save_dir: Directory for saving checkpoints.
        metric: Metric name to monitor (e.g., 'val_cer').
        mode: 'min' to save when metric decreases, 'max' when it increases.
        save_best: Whether to save the best model.
        save_last: Whether to save the latest model each epoch.
    """

    def __init__(
        self,
        save_dir: str | Path = "checkpoints",
        metric: str = "val_cer",
        mode: str = "min",
        save_best: bool = True,
        save_last: bool = True,
    ):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.metric = metric
        self.mode = mode
        self.save_best = save_best
        self.save_last = save_last

        self.best_value = float("inf") if mode == "min" else float("-inf")
        self.best_epoch = -1

    def on_epoch_end(self, trainer: Any, epoch: int, metrics: dict[str, float]) -> None:
        if self.save_last:
            path = self.save_dir / "last.pt"
            self._save_checkpoint(trainer, epoch, metrics, path)

        if self.save_best and self.metric in metrics:
            current = metrics[self.metric]
            is_better = (
                current < self.best_value if self.mode == "min" else current > self.best_value
            )

            if is_better:
                self.best_value = current
                self.best_epoch = epoch
                path = self.save_dir / "best.pt"
                self._save_checkpoint(trainer, epoch, metrics, path)
                logger.info(
                    f"New best {self.metric}: {current:.4f} at epoch {epoch}. "
                    f"Saved to {path}"
                )

    def _save_checkpoint(
        self,
        trainer: Any,
        epoch: int,
        metrics: dict[str, float],
        path: Path,
    ) -> None:
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": trainer.model.state_dict(),
            "optimizer_state_dict": trainer.optimizer.state_dict(),
            "metrics": metrics,
            "best_value": self.best_value,
            "config": dict(trainer.cfg) if hasattr(trainer, "cfg") else {},
        }
        if trainer.scheduler is not None:
            checkpoint["scheduler_state_dict"] = trainer.scheduler.state_dict()
        if trainer.scaler is not None:
            checkpoint["scaler_state_dict"] = trainer.scaler.state_dict()

        torch.save(checkpoint, path)


class EarlyStopping(Callback):
    """Stop training when a monitored metric stops improving.

    Args:
        patience: Number of epochs to wait for improvement.
        metric: Metric name to monitor.
        mode: 'min' or 'max'.
        min_delta: Minimum change to qualify as improvement.
    """

    def __init__(
        self,
        patience: int = 15,
        metric: str = "val_cer",
        mode: str = "min",
        min_delta: float = 0.0001,
    ):
        self.patience = patience
        self.metric = metric
        self.mode = mode
        self.min_delta = min_delta

        self.best_value = float("inf") if mode == "min" else float("-inf")
        self.counter = 0
        self.should_stop = False

    def on_epoch_end(self, trainer: Any, epoch: int, metrics: dict[str, float]) -> None:
        if self.metric not in metrics:
            return

        current = metrics[self.metric]

        if self.mode == "min":
            is_better = current < self.best_value - self.min_delta
        else:
            is_better = current > self.best_value + self.min_delta

        if is_better:
            self.best_value = current
            self.counter = 0
        else:
            self.counter += 1
            logger.info(
                f"EarlyStopping: {self.metric} did not improve. "
                f"Counter: {self.counter}/{self.patience}"
            )

        if self.counter >= self.patience:
            self.should_stop = True
            logger.info(f"EarlyStopping: Stopping training at epoch {epoch}")


class TensorBoardLogger(Callback):
    """Log metrics to TensorBoard.

    Args:
        log_dir: TensorBoard log directory.
        log_interval: Log training metrics every N batches.
    """

    def __init__(self, log_dir: str | Path = "runs", log_interval: int = 50):
        self.log_dir = Path(log_dir)
        self.log_interval = log_interval
        self._writer = None

    @property
    def writer(self):
        if self._writer is None:
            from torch.utils.tensorboard import SummaryWriter

            self._writer = SummaryWriter(str(self.log_dir))
        return self._writer

    def on_batch_end(
        self, trainer: Any, batch_idx: int, loss: float, metrics: dict[str, float]
    ) -> None:
        if batch_idx % self.log_interval == 0:
            global_step = trainer.global_step
            self.writer.add_scalar("train/loss", loss, global_step)
            for key, value in metrics.items():
                self.writer.add_scalar(f"train/{key}", value, global_step)

    def on_epoch_end(self, trainer: Any, epoch: int, metrics: dict[str, float]) -> None:
        for key, value in metrics.items():
            self.writer.add_scalar(f"epoch/{key}", value, epoch)

    def on_train_end(self, trainer: Any) -> None:
        if self._writer is not None:
            self._writer.close()


class WandBLogger(Callback):
    """Log metrics to Weights & Biases.

    Args:
        project: W&B project name.
        config: Configuration dict to log.
        log_interval: Log training metrics every N batches.
    """

    def __init__(
        self,
        project: str = "orohandwriting",
        config: Optional[dict] = None,
        log_interval: int = 50,
    ):
        self.project = project
        self.config = config
        self.log_interval = log_interval
        self._run = None

    def on_train_start(self, trainer: Any) -> None:
        try:
            import wandb

            self._run = wandb.init(
                project=self.project,
                config=self.config,
                reinit=True,
            )
        except ImportError:
            logger.warning("wandb not installed. WandB logging disabled.")

    def on_batch_end(
        self, trainer: Any, batch_idx: int, loss: float, metrics: dict[str, float]
    ) -> None:
        if self._run and batch_idx % self.log_interval == 0:
            import wandb

            log_data = {"train/loss": loss, "global_step": trainer.global_step}
            log_data.update({f"train/{k}": v for k, v in metrics.items()})
            wandb.log(log_data)

    def on_epoch_end(self, trainer: Any, epoch: int, metrics: dict[str, float]) -> None:
        if self._run:
            import wandb

            log_data = {"epoch": epoch}
            log_data.update(metrics)
            wandb.log(log_data)

    def on_train_end(self, trainer: Any) -> None:
        if self._run:
            import wandb

            wandb.finish()


class MetricsHistory(Callback):
    """Track and save training history.

    Args:
        save_path: Path to save metrics history as JSON.
    """

    def __init__(self, save_path: Optional[str | Path] = None):
        self.save_path = Path(save_path) if save_path else None
        self.history: list[dict[str, Any]] = []

    def on_epoch_end(self, trainer: Any, epoch: int, metrics: dict[str, float]) -> None:
        entry = {"epoch": epoch, "timestamp": time.time(), **metrics}
        self.history.append(entry)

        if self.save_path:
            self.save_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.save_path, "w") as f:
                json.dump(self.history, f, indent=2)
