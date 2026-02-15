"""PyTorch Dataset classes for Afaan Oromo handwriting recognition.

Provides datasets for loading image-label pairs from CSV manifests,
supporting both line-level and word-level recognition tasks.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.alphabet import QubeeAlphabet, get_alphabet
from src.preprocessing.normalize import normalize_image


class OroHandwritingDataset(Dataset):
    """Dataset for loading handwriting images with text labels.

    Reads image paths and transcriptions from a CSV manifest file.
    CSV format: image_path, text [, document_type, writer_id]

    Args:
        manifest_path: Path to CSV file with columns 'image_path' and 'text'.
        data_root: Root directory for resolving relative image paths.
        alphabet: QubeeAlphabet for text encoding. Uses default if None.
        transform: Optional image augmentation transform (albumentations).
        target_height: Height to normalize images to.
        max_width: Maximum width for normalized images.
        preprocessing: Whether to apply preprocessing (normalize height).
    """

    def __init__(
        self,
        manifest_path: str | Path,
        data_root: str | Path = ".",
        alphabet: Optional[QubeeAlphabet] = None,
        transform: Optional[Callable] = None,
        target_height: int = 64,
        max_width: int = 800,
        preprocessing: bool = True,
    ):
        self.manifest_path = Path(manifest_path)
        self.data_root = Path(data_root)
        self.alphabet = alphabet or get_alphabet()
        self.transform = transform
        self.target_height = target_height
        self.max_width = max_width
        self.preprocessing = preprocessing

        # Load manifest
        self.df = pd.read_csv(self.manifest_path)

        # Validate required columns
        required_cols = {"image_path", "text"}
        if not required_cols.issubset(set(self.df.columns)):
            raise ValueError(
                f"Manifest must contain columns {required_cols}. "
                f"Found: {set(self.df.columns)}"
            )

        # Drop rows with missing text
        self.df = self.df.dropna(subset=["text"]).reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Get a single sample.

        Returns:
            Dictionary with keys:
                - 'image': torch.Tensor of shape (1, H, W) normalized to [0, 1]
                - 'text': Original text string
                - 'target': Encoded text as torch.LongTensor
                - 'target_length': Length of the encoded target
                - 'image_path': Path to the source image
        """
        row = self.df.iloc[idx]
        image_path = self.data_root / row["image_path"]
        text = str(row["text"])

        # Load image
        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            # Return a blank image if file not found
            image = np.full((self.target_height, self.max_width), 255, dtype=np.uint8)

        # Preprocess
        if self.preprocessing:
            image = normalize_image(
                image,
                target_height=self.target_height,
                max_width=self.max_width,
                keep_aspect_ratio=True,
            )

        # Apply augmentation transform
        if self.transform is not None:
            transformed = self.transform(image=image)
            image = transformed["image"]

        # Convert to float tensor [0, 1] with channel dimension
        image_tensor = torch.from_numpy(image).float() / 255.0
        if image_tensor.dim() == 2:
            image_tensor = image_tensor.unsqueeze(0)  # (1, H, W)

        # Encode text
        target = self.alphabet.encode(text)
        target_tensor = torch.LongTensor(target)

        result = {
            "image": image_tensor,
            "text": text,
            "target": target_tensor,
            "target_length": len(target),
            "image_path": str(image_path),
        }

        # Include optional metadata
        if "document_type" in self.df.columns:
            result["document_type"] = row.get("document_type", "unknown")
        if "writer_id" in self.df.columns:
            result["writer_id"] = row.get("writer_id", "unknown")

        return result


class SyntheticDataset(Dataset):
    """Dataset wrapper for synthetic data stored as image files.

    Loads pre-generated synthetic images from a directory.

    Args:
        image_dir: Directory containing synthetic images.
        labels_file: Path to labels file (CSV with image_name, text).
        alphabet: QubeeAlphabet for text encoding.
        transform: Optional augmentation transform.
        target_height: Target image height.
        max_width: Maximum image width.
    """

    def __init__(
        self,
        image_dir: str | Path,
        labels_file: str | Path,
        alphabet: Optional[QubeeAlphabet] = None,
        transform: Optional[Callable] = None,
        target_height: int = 64,
        max_width: int = 800,
    ):
        self.image_dir = Path(image_dir)
        self.alphabet = alphabet or get_alphabet()
        self.transform = transform
        self.target_height = target_height
        self.max_width = max_width

        self.df = pd.read_csv(labels_file)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.df.iloc[idx]
        image_path = self.image_dir / row["image_name"]
        text = str(row["text"])

        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            image = np.full((self.target_height, self.max_width), 255, dtype=np.uint8)

        image = normalize_image(
            image,
            target_height=self.target_height,
            max_width=self.max_width,
        )

        if self.transform is not None:
            transformed = self.transform(image=image)
            image = transformed["image"]

        image_tensor = torch.from_numpy(image).float() / 255.0
        if image_tensor.dim() == 2:
            image_tensor = image_tensor.unsqueeze(0)

        target = self.alphabet.encode(text)

        return {
            "image": image_tensor,
            "text": text,
            "target": torch.LongTensor(target),
            "target_length": len(target),
            "image_path": str(image_path),
        }
