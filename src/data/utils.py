"""Data loading utilities: collate functions, vocabulary helpers, and data loaders."""

from __future__ import annotations

from typing import Any, Optional

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from src.alphabet import QubeeAlphabet, get_alphabet


def collate_fn_ctc(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate function for CTC-based models (CRNN).

    Pads images to the same width and concatenates targets.
    Returns target lengths for CTC loss computation.

    Args:
        batch: List of sample dictionaries from OroHandwritingDataset.

    Returns:
        Collated batch dictionary with:
            - images: (B, 1, H, W_max) padded image batch
            - targets: (sum_of_target_lengths,) concatenated targets
            - target_lengths: (B,) individual target lengths
            - input_lengths: (B,) sequence lengths after CNN (width / stride)
            - texts: List of original text strings
    """
    images = []
    targets = []
    target_lengths = []
    texts = []
    image_paths = []

    for sample in batch:
        images.append(sample["image"])
        targets.append(sample["target"])
        target_lengths.append(sample["target_length"])
        texts.append(sample["text"])
        image_paths.append(sample.get("image_path", ""))

    # Pad images to same width
    max_width = max(img.shape[-1] for img in images)
    padded_images = []
    for img in images:
        # img shape: (1, H, W)
        pad_w = max_width - img.shape[-1]
        if pad_w > 0:
            padding = torch.ones(img.shape[0], img.shape[1], pad_w)  # White padding
            img = torch.cat([img, padding], dim=-1)
        padded_images.append(img)

    images_tensor = torch.stack(padded_images, dim=0)  # (B, 1, H, W)
    targets_tensor = torch.cat(targets)  # (sum_lengths,)
    target_lengths_tensor = torch.IntTensor(target_lengths)  # (B,)

    # Input lengths: width after CNN processing
    # For VGG-style backbone with 4 pool layers of stride 2 in width direction
    # This is approximate; actual value depends on model architecture
    input_width = images_tensor.shape[-1]
    # Each pool halves width (approximately): 4 pools with stride 2 in width
    # But some pools are (2,1) so only 2 pools affect width
    cnn_output_width = input_width // 4  # Approximate for VGG backbone
    input_lengths = torch.IntTensor([cnn_output_width] * len(batch))

    return {
        "images": images_tensor,
        "targets": targets_tensor,
        "target_lengths": target_lengths_tensor,
        "input_lengths": input_lengths,
        "texts": texts,
        "image_paths": image_paths,
    }


def collate_fn_seq2seq(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate function for seq2seq models (TrOCR).

    Pads both images and targets for batch processing.

    Args:
        batch: List of sample dictionaries.

    Returns:
        Collated batch dictionary with padded tensors.
    """
    images = []
    targets = []
    target_lengths = []
    texts = []

    for sample in batch:
        images.append(sample["image"])
        targets.append(sample["target"])
        target_lengths.append(sample["target_length"])
        texts.append(sample["text"])

    # Pad images to same width
    max_width = max(img.shape[-1] for img in images)
    padded_images = []
    for img in images:
        pad_w = max_width - img.shape[-1]
        if pad_w > 0:
            padding = torch.ones(img.shape[0], img.shape[1], pad_w)
            img = torch.cat([img, padding], dim=-1)
        padded_images.append(img)

    images_tensor = torch.stack(padded_images, dim=0)

    # Pad targets
    max_target_len = max(len(t) for t in targets)
    padded_targets = torch.zeros(len(batch), max_target_len, dtype=torch.long)
    for i, t in enumerate(targets):
        padded_targets[i, : len(t)] = t

    target_lengths_tensor = torch.IntTensor(target_lengths)

    return {
        "images": images_tensor,
        "targets": padded_targets,
        "target_lengths": target_lengths_tensor,
        "texts": texts,
    }


def create_data_loaders(
    train_dataset: Dataset,
    val_dataset: Optional[Dataset] = None,
    test_dataset: Optional[Dataset] = None,
    batch_size: int = 32,
    num_workers: int = 4,
    pin_memory: bool = True,
    collate_fn: str = "ctc",
) -> dict[str, DataLoader]:
    """Create DataLoader instances for train/val/test splits.

    Args:
        train_dataset: Training dataset.
        val_dataset: Validation dataset (optional).
        test_dataset: Test dataset (optional).
        batch_size: Batch size.
        num_workers: Number of data loading workers.
        pin_memory: Pin memory for GPU transfer.
        collate_fn: Collate function type ('ctc' or 'seq2seq').

    Returns:
        Dictionary mapping split names to DataLoader instances.
    """
    fn = collate_fn_ctc if collate_fn == "ctc" else collate_fn_seq2seq

    loaders: dict[str, DataLoader] = {}

    loaders["train"] = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=fn,
        drop_last=True,
    )

    if val_dataset is not None:
        loaders["val"] = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            collate_fn=fn,
        )

    if test_dataset is not None:
        loaders["test"] = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            collate_fn=fn,
        )

    return loaders
