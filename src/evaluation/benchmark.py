"""Ablation study and benchmarking framework.

Runs systematic experiments across different configurations to evaluate
the impact of various components on recognition accuracy.
"""

from __future__ import annotations

import csv
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from omegaconf import DictConfig, OmegaConf

logger = logging.getLogger(__name__)


@dataclass
class ExperimentResult:
    """Result of a single experiment run."""

    name: str
    config: dict[str, Any]
    metrics: dict[str, float]
    duration_seconds: float
    timestamp: float = 0.0
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "config": self.config,
            "metrics": self.metrics,
            "duration_seconds": self.duration_seconds,
            "timestamp": self.timestamp,
            "notes": self.notes,
        }


class BenchmarkRunner:
    """Run ablation studies and benchmarks across configurations.

    Supports:
    - Running experiments with different model configs
    - Comparing preprocessing techniques
    - Evaluating impact of augmentation strategies
    - Logging results to CSV and JSON

    Args:
        output_dir: Directory for saving results.
        base_config: Base configuration to modify for each experiment.
    """

    def __init__(
        self,
        output_dir: str | Path = "results",
        base_config: Optional[DictConfig | dict] = None,
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.base_config = base_config or {}
        self.results: list[ExperimentResult] = []

    def run_experiment(
        self,
        name: str,
        train_fn: Any,
        eval_fn: Any,
        config_overrides: Optional[dict[str, Any]] = None,
        notes: str = "",
    ) -> ExperimentResult:
        """Run a single experiment.

        Args:
            name: Experiment name/identifier.
            train_fn: Callable that takes config and returns a trained model.
            eval_fn: Callable that takes model and config, returns metrics dict.
            config_overrides: Dict of config values to override.
            notes: Optional notes about this experiment.

        Returns:
            ExperimentResult with metrics and timing.
        """
        logger.info(f"Starting experiment: {name}")

        # Create experiment config
        if isinstance(self.base_config, DictConfig):
            cfg = OmegaConf.to_container(self.base_config, resolve=True)
        else:
            cfg = dict(self.base_config)

        if config_overrides:
            cfg = self._deep_merge(cfg, config_overrides)

        # Run training
        start_time = time.time()
        model = train_fn(cfg)
        train_duration = time.time() - start_time

        # Run evaluation
        eval_start = time.time()
        metrics = eval_fn(model, cfg)
        eval_duration = time.time() - eval_start

        total_duration = train_duration + eval_duration

        result = ExperimentResult(
            name=name,
            config=config_overrides or {},
            metrics=metrics,
            duration_seconds=total_duration,
            timestamp=time.time(),
            notes=notes,
        )

        self.results.append(result)
        logger.info(f"Experiment '{name}' completed in {total_duration:.1f}s: {metrics}")

        return result

    def add_result(self, result: ExperimentResult) -> None:
        """Add an externally computed result.

        Args:
            result: ExperimentResult to add.
        """
        self.results.append(result)

    def save_results(self, filename: str = "benchmark_results") -> tuple[Path, Path]:
        """Save all results to CSV and JSON files.

        Args:
            filename: Base filename (without extension).

        Returns:
            Tuple of (csv_path, json_path).
        """
        csv_path = self.output_dir / f"{filename}.csv"
        json_path = self.output_dir / f"{filename}.json"

        # Save JSON
        with open(json_path, "w") as f:
            json.dump([r.to_dict() for r in self.results], f, indent=2)

        # Save CSV (flattened)
        if self.results:
            # Collect all metric keys
            all_metric_keys = set()
            for r in self.results:
                all_metric_keys.update(r.metrics.keys())
            metric_keys = sorted(all_metric_keys)

            with open(csv_path, "w", newline="") as f:
                writer = csv.writer(f)
                header = ["name", "duration_seconds", "notes"] + metric_keys
                writer.writerow(header)

                for r in self.results:
                    row = [r.name, f"{r.duration_seconds:.1f}", r.notes]
                    row.extend([r.metrics.get(k, "") for k in metric_keys])
                    writer.writerow(row)

        logger.info(f"Results saved to {csv_path} and {json_path}")
        return csv_path, json_path

    def print_summary(self) -> None:
        """Print a formatted summary of all results."""
        if not self.results:
            print("No results to display.")
            return

        print("\n" + "=" * 80)
        print("BENCHMARK RESULTS SUMMARY")
        print("=" * 80)

        for r in self.results:
            print(f"\n--- {r.name} ({r.duration_seconds:.1f}s) ---")
            for key, value in sorted(r.metrics.items()):
                if isinstance(value, float):
                    print(f"  {key}: {value:.4f}")
                else:
                    print(f"  {key}: {value}")

        # Best results
        print("\n" + "-" * 40)
        metric_keys = set()
        for r in self.results:
            metric_keys.update(r.metrics.keys())

        for metric in sorted(metric_keys):
            values = [(r.name, r.metrics.get(metric, float("inf"))) for r in self.results]
            values = [(n, v) for n, v in values if isinstance(v, (int, float))]

            if values:
                if "error" in metric.lower() or "loss" in metric.lower():
                    best = min(values, key=lambda x: x[1])
                else:
                    best = max(values, key=lambda x: x[1])
                print(f"Best {metric}: {best[0]} ({best[1]:.4f})")

        print("=" * 80)

    @staticmethod
    def _deep_merge(base: dict, override: dict) -> dict:
        """Deep merge two dictionaries."""
        result = dict(base)
        for key, value in override.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = BenchmarkRunner._deep_merge(result[key], value)
            else:
                result[key] = value
        return result
