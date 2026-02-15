#!/usr/bin/env python3
"""CLI inference tool for OroHandwriting.

Usage:
    python scripts/infer.py --image path/to/document.jpg --checkpoint checkpoints/best.pt
    python scripts/infer.py --image-dir path/to/images/ --checkpoint checkpoints/best.pt --output results/
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import torch

from src.alphabet import get_alphabet
from src.config import load_config
from src.inference.recognizer import Recognizer
from src.models.crnn import CRNN
from src.models.trocr import TrOCRModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Run OCR inference")
    parser.add_argument("--image", type=str, help="Single image path")
    parser.add_argument("--image-dir", type=str, help="Directory of images")
    parser.add_argument("--checkpoint", type=str, required=True, help="Model checkpoint")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Config path")
    parser.add_argument("--model", type=str, default=None, help="Model type (crnn/trocr)")
    parser.add_argument("--output", type=str, default=None, help="Output directory for results")
    parser.add_argument("--decoder", type=str, default="greedy", help="Decoder (greedy/beam_search)")
    parser.add_argument("--beam-width", type=int, default=10, help="Beam width for beam search")
    args = parser.parse_args()

    if not args.image and not args.image_dir:
        parser.error("Provide --image or --image-dir")

    cfg = load_config(config_path=args.config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    alphabet = get_alphabet()

    # Determine model type
    model_name = args.model or cfg.get("model", {}).get("name", "crnn")

    # Load model
    if model_name == "crnn":
        model = CRNN(num_classes=alphabet.num_classes, cfg=dict(cfg))
        checkpoint = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
    elif model_name == "trocr":
        model = TrOCRModel(cfg=dict(cfg))
        model.load(args.checkpoint)
    else:
        logger.error(f"Unknown model: {model_name}")
        sys.exit(1)

    # Update inference config
    cfg_dict = dict(cfg) if not isinstance(cfg, dict) else cfg
    cfg_dict["inference"] = cfg_dict.get("inference", {})
    cfg_dict["inference"]["decoder"] = args.decoder
    cfg_dict["inference"]["beam_width"] = args.beam_width
    cfg_dict["model"] = {"name": model_name}

    # Create recognizer
    recognizer = Recognizer(
        model=model,
        cfg=cfg_dict,
        alphabet=alphabet,
        device=device,
    )

    # Collect images
    image_paths = []
    if args.image:
        image_paths.append(Path(args.image))
    if args.image_dir:
        exts = {".jpg", ".jpeg", ".png", ".tiff", ".tif", ".bmp"}
        image_dir = Path(args.image_dir)
        image_paths.extend(
            p for p in sorted(image_dir.iterdir()) if p.suffix.lower() in exts
        )

    if not image_paths:
        logger.error("No images found")
        sys.exit(1)

    logger.info(f"Processing {len(image_paths)} image(s)...")

    results = []
    for img_path in image_paths:
        logger.info(f"Processing: {img_path}")
        result = recognizer.recognize_file(img_path)

        print(f"\n{'='*60}")
        print(f"File: {img_path}")
        print(f"Lines: {result.num_lines}")
        print(f"Confidence: {result.average_confidence:.2%}")
        print(f"{'='*60}")
        print(result.full_text)
        print()

        results.append({
            "file": str(img_path),
            "text": result.full_text,
            "num_lines": result.num_lines,
            "confidence": result.average_confidence,
            "lines": [
                {
                    "text": line.text,
                    "confidence": line.confidence,
                    "bbox": list(line.bbox),
                }
                for line in result.lines
            ],
        })

    # Save results if output specified
    if args.output:
        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)
        output_file = output_dir / "inference_results.json"
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        logger.info(f"Results saved to {output_file}")


if __name__ == "__main__":
    main()
