#!/usr/bin/env python3
"""Export trained model to ONNX format for optimized inference.

Usage:
    python scripts/export_model.py --checkpoint checkpoints/best.pt --output models/crnn.onnx
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from src.alphabet import get_alphabet
from src.config import load_config
from src.models.crnn import CRNN

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Export model to ONNX")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--config", type=str, default="configs/crnn.yaml")
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--input-height", type=int, default=64)
    parser.add_argument("--input-width", type=int, default=800)
    parser.add_argument("--opset", type=int, default=14)
    args = parser.parse_args()

    cfg = load_config(config_path=args.config)
    alphabet = get_alphabet()

    model_name = cfg.get("model", {}).get("name", "crnn")

    if model_name != "crnn":
        logger.error(
            "ONNX export currently supports CRNN only. "
            "For TrOCR, use HuggingFace's built-in export."
        )
        sys.exit(1)

    # Load model
    model = CRNN(num_classes=alphabet.num_classes, cfg=dict(cfg))
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    logger.info(f"Model loaded from {args.checkpoint}")

    # Create dummy input
    dummy_input = torch.randn(1, 1, args.input_height, args.input_width)

    # Export
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        opset_version=args.opset,
        input_names=["image"],
        output_names=["log_probs"],
        dynamic_axes={
            "image": {0: "batch_size", 3: "width"},
            "log_probs": {0: "sequence_length", 1: "batch_size"},
        },
    )

    logger.info(f"Model exported to {output_path}")

    # Verify with ONNX runtime
    try:
        import onnxruntime as ort

        session = ort.InferenceSession(str(output_path))
        outputs = session.run(None, {"image": dummy_input.numpy()})
        logger.info(f"ONNX verification passed. Output shape: {outputs[0].shape}")
    except ImportError:
        logger.info("Install onnxruntime to verify export: pip install onnxruntime")


if __name__ == "__main__":
    main()
