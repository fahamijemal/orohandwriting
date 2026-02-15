#!/usr/bin/env python3
"""Training entry point for OroHandwriting models.

Usage:
    python scripts/train.py --config configs/crnn.yaml
    python scripts/train.py --config configs/trocr.yaml training.lr=0.0005
"""

import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from src.alphabet import get_alphabet
from src.config import get_device, parse_args_and_load_config, save_config
from src.data.augmentation import get_augmentation_from_config, get_val_transform
from src.data.dataset import OroHandwritingDataset
from src.data.utils import create_data_loaders
from src.models.crnn import CRNN
from src.models.trocr import TrOCRModel
from src.training.callbacks import (
    EarlyStopping,
    MetricsHistory,
    ModelCheckpoint,
    TensorBoardLogger,
    WandBLogger,
)
from src.training.trainer import Trainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    # Load configuration
    cfg = parse_args_and_load_config()
    device = get_device(cfg)

    logger.info(f"Configuration loaded. Model: {cfg.get('model', {}).get('name', 'crnn')}")
    logger.info(f"Device: {device}")

    # Set random seed
    seed = cfg.get("project", {}).get("seed", 42)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Initialize alphabet
    alpha_cfg = cfg.get("alphabet", {})
    alphabet = get_alphabet(
        include_digits=alpha_cfg.get("include_digits", True),
        include_punctuation=alpha_cfg.get("include_punctuation", True),
        case_sensitive=alpha_cfg.get("case_sensitive", False),
    )
    logger.info(f"Alphabet: {alphabet}")

    # Create datasets
    dataset_cfg = cfg.get("dataset", {})
    train_transform = get_augmentation_from_config(dict(cfg))
    val_transform = get_val_transform()

    train_manifest = dataset_cfg.get("train_manifest", "data/splits/train.csv")
    val_manifest = dataset_cfg.get("val_manifest", "data/splits/val.csv")

    preproc_cfg = cfg.get("preprocessing", {})
    target_height = preproc_cfg.get("target_height", 64)
    max_width = preproc_cfg.get("max_width", 800)

    if not Path(train_manifest).exists():
        logger.error(
            f"Training manifest not found: {train_manifest}\n"
            f"Run 'python scripts/generate_synthetic.py' first to create training data,\n"
            f"then 'python scripts/prepare_dataset.py' to create splits."
        )
        sys.exit(1)

    train_dataset = OroHandwritingDataset(
        manifest_path=train_manifest,
        alphabet=alphabet,
        transform=train_transform,
        target_height=target_height,
        max_width=max_width,
    )

    val_dataset = None
    if Path(val_manifest).exists():
        val_dataset = OroHandwritingDataset(
            manifest_path=val_manifest,
            alphabet=alphabet,
            transform=val_transform,
            target_height=target_height,
            max_width=max_width,
        )

    logger.info(f"Training samples: {len(train_dataset)}")
    if val_dataset:
        logger.info(f"Validation samples: {len(val_dataset)}")

    # Create data loaders
    train_cfg = cfg.get("training", {})
    model_name = cfg.get("model", {}).get("name", "crnn")
    collate_type = "ctc" if model_name == "crnn" else "seq2seq"

    loaders = create_data_loaders(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        batch_size=train_cfg.get("batch_size", 32),
        num_workers=dataset_cfg.get("num_workers", 4),
        pin_memory=dataset_cfg.get("pin_memory", True),
        collate_fn=collate_type,
    )

    # Create model
    if model_name == "crnn":
        model = CRNN(num_classes=alphabet.num_classes, cfg=dict(cfg))
        logger.info(
            f"CRNN model created. Parameters: "
            f"{sum(p.numel() for p in model.parameters()):,}"
        )
    elif model_name == "trocr":
        model = TrOCRModel(cfg=dict(cfg))
        model.load_pretrained()
        # Freeze encoder initially
        freeze_epochs = cfg.get("model", {}).get("freeze_encoder_epochs", 5)
        if freeze_epochs > 0:
            model.freeze_encoder()
            logger.info(f"TrOCR encoder frozen for first {freeze_epochs} epochs")
    else:
        logger.error(f"Unknown model: {model_name}")
        sys.exit(1)

    # Setup callbacks
    checkpoint_dir = Path(cfg.get("paths", {}).get("checkpoint_dir", "checkpoints"))
    log_dir = Path(cfg.get("paths", {}).get("log_dir", "runs"))
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    callbacks = []

    # Checkpoint
    ckpt_cfg = train_cfg.get("checkpoint", {})
    callbacks.append(
        ModelCheckpoint(
            save_dir=checkpoint_dir,
            metric=ckpt_cfg.get("metric", "val_cer"),
            mode=ckpt_cfg.get("mode", "min"),
            save_best=ckpt_cfg.get("save_best", True),
            save_last=ckpt_cfg.get("save_last", True),
        )
    )

    # Early stopping
    es_cfg = train_cfg.get("early_stopping", {})
    if es_cfg.get("enabled", True):
        callbacks.append(
            EarlyStopping(
                patience=es_cfg.get("patience", 15),
                metric=es_cfg.get("metric", "val_cer"),
                mode=es_cfg.get("mode", "min"),
            )
        )

    # Logging
    log_cfg = train_cfg.get("logging", {})
    if log_cfg.get("tensorboard", True):
        callbacks.append(
            TensorBoardLogger(
                log_dir=log_dir,
                log_interval=log_cfg.get("log_interval", 50),
            )
        )
    if log_cfg.get("wandb", False):
        callbacks.append(
            WandBLogger(
                project="orohandwriting",
                config=dict(cfg),
                log_interval=log_cfg.get("log_interval", 50),
            )
        )

    # Metrics history
    callbacks.append(MetricsHistory(save_path=log_dir / "history.json"))

    # Save config
    save_config(cfg, checkpoint_dir / "config.yaml")

    # Create trainer and train
    trainer = Trainer(
        model=model,
        cfg=dict(cfg),
        train_loader=loaders["train"],
        val_loader=loaders.get("val"),
        alphabet=alphabet,
        callbacks=callbacks,
        device=device,
    )

    # Resume from checkpoint if specified
    resume_path = None
    for arg in sys.argv[1:]:
        if arg.startswith("--resume"):
            idx = sys.argv.index(arg)
            if idx + 1 < len(sys.argv):
                resume_path = sys.argv[idx + 1]

    if resume_path and Path(resume_path).exists():
        trainer.load_checkpoint(resume_path)
        logger.info(f"Resumed from checkpoint: {resume_path}")

    result = trainer.train()

    logger.info("Training completed!")
    if "stopped_epoch" in result:
        logger.info(f"Early stopped at epoch {result['stopped_epoch']}")


if __name__ == "__main__":
    main()
