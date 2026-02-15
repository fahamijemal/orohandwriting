#!/usr/bin/env python3
"""Prepare dataset splits (train/val/test) from annotated data.

Usage:
    python scripts/prepare_dataset.py --config configs/default.yaml
    python scripts/prepare_dataset.py --data-dir data/synthetic --split 0.7 0.15 0.15
"""

import argparse
import csv
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from src.config import load_config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Prepare dataset splits")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--data-dir", type=str, default=None, help="Data directory with labels.csv")
    parser.add_argument(
        "--split", type=float, nargs=3, default=[0.7, 0.15, 0.15],
        help="Train/val/test split ratios"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(config_path=args.config)

    # Find data sources
    data_dirs = []
    if args.data_dir:
        data_dirs.append(Path(args.data_dir))
    else:
        # Check for synthetic data
        synth_dir = Path(cfg.get("paths", {}).get("synthetic_dir", "data/synthetic"))
        if (synth_dir / "labels.csv").exists():
            data_dirs.append(synth_dir)

        # Check for annotated data
        annot_dir = Path(cfg.get("paths", {}).get("annotations_dir", "data/annotations"))
        if (annot_dir / "labels.csv").exists():
            data_dirs.append(annot_dir)

    if not data_dirs:
        logger.error(
            "No data found. Run 'python scripts/generate_synthetic.py' first "
            "or provide --data-dir."
        )
        sys.exit(1)

    # Collect all samples
    all_rows = []
    for data_dir in data_dirs:
        labels_file = data_dir / "labels.csv"
        if not labels_file.exists():
            continue

        logger.info(f"Loading data from {labels_file}")
        with open(labels_file, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                # Resolve image path relative to data dir
                image_name = row.get("image_name", row.get("image_path", ""))
                images_subdir = data_dir / "images"
                if images_subdir.exists():
                    image_path = str(images_subdir / image_name)
                else:
                    image_path = str(data_dir / image_name)

                all_rows.append({
                    "image_path": image_path,
                    "text": row.get("text", ""),
                    "source": str(data_dir),
                })

    if not all_rows:
        logger.error("No samples found in data directories")
        sys.exit(1)

    logger.info(f"Total samples: {len(all_rows)}")

    # Shuffle and split
    np.random.seed(args.seed)
    indices = np.random.permutation(len(all_rows))

    train_ratio, val_ratio, test_ratio = args.split
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 0.01, "Ratios must sum to 1.0"

    n = len(all_rows)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)

    splits = {
        "train": indices[:train_end],
        "val": indices[train_end:val_end],
        "test": indices[val_end:],
    }

    # Write split files
    output_dir = Path(args.output_dir or cfg.get("paths", {}).get("splits_dir", "data/splits"))
    output_dir.mkdir(parents=True, exist_ok=True)

    for split_name, split_indices in splits.items():
        output_file = output_dir / f"{split_name}.csv"
        with open(output_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["image_path", "text"])
            writer.writeheader()
            for idx in split_indices:
                writer.writerow({
                    "image_path": all_rows[idx]["image_path"],
                    "text": all_rows[idx]["text"],
                })

        logger.info(f"{split_name}: {len(split_indices)} samples -> {output_file}")

    logger.info("Dataset splits created successfully!")


if __name__ == "__main__":
    main()
