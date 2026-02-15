#!/usr/bin/env python3
"""Generate synthetic Afaan Oromo handwriting data for training.

Usage:
    python scripts/generate_synthetic.py --config configs/default.yaml
    python scripts/generate_synthetic.py --num-samples 5000 --output data/synthetic
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.data.synthetic import SyntheticDataGenerator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic training data")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-degrade", action="store_true", help="Skip degradation")
    args = parser.parse_args()

    cfg = load_config(config_path=args.config)
    synth_cfg = cfg.get("synthetic", {})

    num_samples = args.num_samples or synth_cfg.get("num_samples", 10000)
    output_dir = args.output or synth_cfg.get("output_dir", "data/synthetic")
    fonts_dir = synth_cfg.get("fonts_dir", "data/fonts")
    image_height = synth_cfg.get("image_height", 64)
    max_width = synth_cfg.get("image_width", 800)
    min_words = synth_cfg.get("min_words", 2)
    max_words = synth_cfg.get("max_words", 10)

    logger.info(f"Generating {num_samples} synthetic samples...")
    logger.info(f"Output: {output_dir}")
    logger.info(f"Image size: {image_height}x{max_width}")

    generator = SyntheticDataGenerator(
        output_dir=output_dir,
        fonts_dir=fonts_dir if Path(fonts_dir).exists() else None,
        image_height=image_height,
        max_width=max_width,
    )

    labels_path = generator.generate(
        num_samples=num_samples,
        min_words=min_words,
        max_words=max_words,
        degrade=not args.no_degrade,
        seed=args.seed,
    )

    logger.info(f"Generated {num_samples} samples. Labels: {labels_path}")
    logger.info(f"Images: {Path(output_dir) / 'images'}")


if __name__ == "__main__":
    main()
