"""Learning rate scheduling strategies for training.

Provides factory functions for creating PyTorch LR schedulers
with optional warmup phases.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    CosineAnnealingWarmRestarts,
    LambdaLR,
    OneCycleLR,
    ReduceLROnPlateau,
    StepLR,
    _LRScheduler,
)


class WarmupScheduler(_LRScheduler):
    """Wraps a scheduler with a linear warmup phase.

    During warmup, LR increases linearly from 0 to the base LR.
    After warmup, the wrapped scheduler takes over.

    Args:
        optimizer: PyTorch optimizer.
        warmup_epochs: Number of warmup epochs.
        total_epochs: Total number of training epochs.
        after_scheduler: Scheduler to use after warmup.
    """

    def __init__(
        self,
        optimizer: Optimizer,
        warmup_epochs: int,
        total_epochs: int,
        after_scheduler: Optional[_LRScheduler] = None,
    ):
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.after_scheduler = after_scheduler
        self._finished_warmup = False
        super().__init__(optimizer)

    def get_lr(self) -> list[float]:
        if self.last_epoch < self.warmup_epochs:
            # Linear warmup
            warmup_factor = (self.last_epoch + 1) / self.warmup_epochs
            return [base_lr * warmup_factor for base_lr in self.base_lrs]

        if self.after_scheduler is not None:
            if not self._finished_warmup:
                self.after_scheduler.base_lrs = self.base_lrs
                self._finished_warmup = True
            return self.after_scheduler.get_last_lr()

        return self.base_lrs

    def step(self, epoch: Optional[int] = None) -> None:
        if self.last_epoch >= self.warmup_epochs and self.after_scheduler is not None:
            self.after_scheduler.step()
        super().step(epoch)


def create_scheduler(
    optimizer: Optimizer,
    name: str = "cosine",
    total_epochs: int = 100,
    warmup_epochs: int = 5,
    min_lr: float = 1e-6,
    steps_per_epoch: Optional[int] = None,
    **kwargs,
) -> _LRScheduler | ReduceLROnPlateau:
    """Create a learning rate scheduler.

    Args:
        optimizer: PyTorch optimizer.
        name: Scheduler name ('cosine', 'one_cycle', 'step', 'reduce_on_plateau').
        total_epochs: Total training epochs.
        warmup_epochs: Number of warmup epochs.
        min_lr: Minimum learning rate.
        steps_per_epoch: Steps per epoch (required for OneCycleLR).
        **kwargs: Additional scheduler-specific parameters.

    Returns:
        LR scheduler instance.
    """
    if name == "cosine":
        base_scheduler = CosineAnnealingLR(
            optimizer,
            T_max=total_epochs - warmup_epochs,
            eta_min=min_lr,
        )
        if warmup_epochs > 0:
            return WarmupScheduler(
                optimizer,
                warmup_epochs=warmup_epochs,
                total_epochs=total_epochs,
                after_scheduler=base_scheduler,
            )
        return base_scheduler

    elif name == "cosine_warm_restarts":
        t_0 = kwargs.get("t_0", 10)
        t_mult = kwargs.get("t_mult", 2)
        base_scheduler = CosineAnnealingWarmRestarts(
            optimizer,
            T_0=t_0,
            T_mult=t_mult,
            eta_min=min_lr,
        )
        if warmup_epochs > 0:
            return WarmupScheduler(
                optimizer,
                warmup_epochs=warmup_epochs,
                total_epochs=total_epochs,
                after_scheduler=base_scheduler,
            )
        return base_scheduler

    elif name == "one_cycle":
        if steps_per_epoch is None:
            raise ValueError("steps_per_epoch required for OneCycleLR")
        max_lr = optimizer.param_groups[0]["lr"]
        return OneCycleLR(
            optimizer,
            max_lr=max_lr,
            total_steps=total_epochs * steps_per_epoch,
            pct_start=warmup_epochs / total_epochs if warmup_epochs > 0 else 0.3,
            anneal_strategy="cos",
            final_div_factor=max_lr / min_lr if min_lr > 0 else 1000,
        )

    elif name == "step":
        step_size = kwargs.get("step_size", 30)
        gamma = kwargs.get("gamma", 0.1)
        base_scheduler = StepLR(optimizer, step_size=step_size, gamma=gamma)
        if warmup_epochs > 0:
            return WarmupScheduler(
                optimizer,
                warmup_epochs=warmup_epochs,
                total_epochs=total_epochs,
                after_scheduler=base_scheduler,
            )
        return base_scheduler

    elif name == "reduce_on_plateau":
        return ReduceLROnPlateau(
            optimizer,
            mode=kwargs.get("mode", "min"),
            factor=kwargs.get("factor", 0.5),
            patience=kwargs.get("patience", 5),
            min_lr=min_lr,
            verbose=True,
        )

    else:
        raise ValueError(f"Unknown scheduler '{name}'")
