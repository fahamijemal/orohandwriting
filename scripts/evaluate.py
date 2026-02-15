#!/usr/bin/env python3
"""Evaluation entry point for OroHandwriting models.

Usage:
    python scripts/evaluate.py --config configs/crnn.yaml --checkpoint checkpoints/best.pt
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from src.alphabet import get_alphabet
from src.config import load_config
from src.data.augmentation import get_val_transform
from src.data.dataset import OroHandwritingDataset
from src.data.utils import create_data_loaders
from src.evaluation.metrics import (
    compute_cer,
    compute_confusion_matrix,
    compute_wer,
    metrics_by_group,
    per_sample_metrics,
)
from src.inference.ctc_decoder import greedy_decode
from src.models.crnn import CRNN
from src.models.trocr import TrOCRModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Evaluate OroHandwriting model")
    parser.add_argument("--config", type=str, required=True, help="Config YAML path")
    parser.add_argument("--checkpoint", type=str, required=True, help="Model checkpoint path")
    parser.add_argument("--split", type=str, default="test", help="Dataset split (test/val)")
    parser.add_argument("--output", type=str, default="results", help="Output directory")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size")
    args = parser.parse_args()

    cfg = load_config(config_path=args.config)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Alphabet
    alphabet = get_alphabet()

    # Load model
    model_name = cfg.get("model", {}).get("name", "crnn")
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

    model.to(device)
    model.eval()
    logger.info(f"Model loaded from {args.checkpoint}")

    # Load test data
    dataset_cfg = cfg.get("dataset", {})
    split_manifest = dataset_cfg.get(f"{args.split}_manifest", f"data/splits/{args.split}.csv")

    if not Path(split_manifest).exists():
        logger.error(f"Test manifest not found: {split_manifest}")
        sys.exit(1)

    test_dataset = OroHandwritingDataset(
        manifest_path=split_manifest,
        alphabet=alphabet,
        transform=get_val_transform(),
    )

    batch_size = args.batch_size or cfg.get("training", {}).get("batch_size", 32)
    collate_type = "ctc" if model_name == "crnn" else "seq2seq"
    loaders = create_data_loaders(
        train_dataset=test_dataset,
        batch_size=batch_size,
        num_workers=2,
        collate_fn=collate_type,
    )
    test_loader = loaders["train"]  # Using train loader on test data (no shuffle needed)

    # Run evaluation
    all_predictions = []
    all_references = []
    all_metadata = []

    logger.info(f"Evaluating on {len(test_dataset)} samples...")

    with torch.no_grad():
        for batch in test_loader:
            images = batch["images"].to(device)
            texts = batch["texts"]

            if model_name == "crnn":
                log_probs = model(images)
                predictions = greedy_decode(log_probs, alphabet=alphabet)
            else:
                if images.shape[1] == 1:
                    images = images.repeat(1, 3, 1, 1)
                predictions = model.generate(images)

            all_predictions.extend(predictions)
            all_references.extend(texts)

            for i, text in enumerate(texts):
                meta = {"document_type": batch.get("document_type", ["unknown"] * len(texts))[i]
                        if "document_type" in batch else "unknown"}
                all_metadata.append(meta)

    # Compute metrics
    cer = compute_cer(all_predictions, all_references)
    wer = compute_wer(all_predictions, all_references)

    logger.info(f"CER: {cer:.4f} ({(1 - cer) * 100:.2f}% accuracy)")
    logger.info(f"WER: {wer:.4f} ({(1 - wer) * 100:.2f}% accuracy)")

    # Per-sample metrics
    sample_metrics = per_sample_metrics(all_predictions, all_references, all_metadata)

    # Group metrics
    group_metrics = metrics_by_group(sample_metrics, "document_type")
    for group, metrics in group_metrics.items():
        logger.info(
            f"  {group}: CER={metrics['mean_cer']:.4f} WER={metrics['mean_wer']:.4f} "
            f"(n={metrics['count']})"
        )

    # Confusion matrix
    confusion = compute_confusion_matrix(all_predictions, all_references)

    # Save results
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "model": model_name,
        "checkpoint": args.checkpoint,
        "split": args.split,
        "num_samples": len(all_predictions),
        "cer": cer,
        "wer": wer,
        "cra": 1 - cer,
        "wra": 1 - wer,
        "per_group": group_metrics,
    }

    with open(output_dir / "evaluation_results.json", "w") as f:
        json.dump(results, f, indent=2)

    with open(output_dir / "per_sample_metrics.json", "w") as f:
        json.dump(sample_metrics, f, indent=2, ensure_ascii=False)

    logger.info(f"Results saved to {output_dir}")


if __name__ == "__main__":
    main()
