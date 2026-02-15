"""Configuration management using OmegaConf.

Loads YAML config files and supports merging defaults with model-specific overrides.
Supports CLI overrides via dotlist notation (e.g., training.lr=0.0005).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Optional

from omegaconf import DictConfig, OmegaConf


_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_CONFIG = _PROJECT_ROOT / "configs" / "default.yaml"


def load_config(
    config_path: Optional[str] = None,
    overrides: Optional[list[str]] = None,
    defaults_path: Optional[str] = None,
) -> DictConfig:
    """Load configuration from YAML files with optional overrides.

    Args:
        config_path: Path to model-specific config YAML.
        overrides: List of dotlist overrides (e.g., ["training.lr=0.0005"]).
        defaults_path: Path to defaults YAML. Uses configs/default.yaml if None.

    Returns:
        Merged DictConfig object.
    """
    defaults_path = defaults_path or str(_DEFAULT_CONFIG)

    # Load base defaults
    if Path(defaults_path).exists():
        base_cfg = OmegaConf.load(defaults_path)
    else:
        base_cfg = OmegaConf.create({})

    # Load model-specific config
    if config_path and Path(config_path).exists():
        model_cfg = OmegaConf.load(config_path)
    else:
        model_cfg = OmegaConf.create({})

    # Merge: model config overrides base defaults
    cfg = OmegaConf.merge(base_cfg, model_cfg)

    # Apply CLI overrides
    if overrides:
        cli_cfg = OmegaConf.from_dotlist(overrides)
        cfg = OmegaConf.merge(cfg, cli_cfg)

    return cfg


def parse_args_and_load_config() -> DictConfig:
    """Parse command-line arguments and load configuration.

    Expected usage:
        python scripts/train.py --config configs/crnn.yaml training.lr=0.0005

    Returns:
        Merged configuration.
    """
    args = sys.argv[1:]
    config_path = None
    overrides = []

    i = 0
    while i < len(args):
        if args[i] == "--config" and i + 1 < len(args):
            config_path = args[i + 1]
            i += 2
        elif "=" in args[i]:
            overrides.append(args[i])
            i += 1
        else:
            i += 1

    return load_config(config_path=config_path, overrides=overrides)


def get_device(cfg: DictConfig) -> str:
    """Resolve the device string from config.

    Args:
        cfg: Configuration with project.device field.

    Returns:
        Device string: 'cuda', 'cpu', or specific device like 'cuda:0'.
    """
    import torch

    device = cfg.get("project", {}).get("device", "auto")
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def save_config(cfg: DictConfig, path: str | Path) -> None:
    """Save configuration to a YAML file.

    Args:
        cfg: Configuration to save.
        path: Output file path.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, str(path))
