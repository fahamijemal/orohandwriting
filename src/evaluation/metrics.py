"""Evaluation metrics for handwriting recognition.

Provides Character Error Rate (CER), Word Error Rate (WER), and
related metrics for assessing recognition quality.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Optional

import editdistance
import numpy as np


def compute_cer(
    predictions: list[str],
    references: list[str],
) -> float:
    """Compute Character Error Rate (CER).

    CER = sum(edit_distance(pred, ref)) / sum(len(ref))

    Args:
        predictions: List of predicted text strings.
        references: List of ground truth text strings.

    Returns:
        CER value (0.0 = perfect, 1.0+ = poor).
    """
    if len(predictions) != len(references):
        raise ValueError(
            f"Predictions ({len(predictions)}) and references ({len(references)}) "
            f"must have the same length."
        )

    total_edit_distance = 0
    total_ref_length = 0

    for pred, ref in zip(predictions, references):
        total_edit_distance += editdistance.eval(pred, ref)
        total_ref_length += max(len(ref), 1)

    return total_edit_distance / max(total_ref_length, 1)


def compute_wer(
    predictions: list[str],
    references: list[str],
) -> float:
    """Compute Word Error Rate (WER).

    WER = sum(word_edit_distance(pred, ref)) / sum(num_words(ref))

    Args:
        predictions: List of predicted text strings.
        references: List of ground truth text strings.

    Returns:
        WER value (0.0 = perfect).
    """
    if len(predictions) != len(references):
        raise ValueError(
            f"Predictions ({len(predictions)}) and references ({len(references)}) "
            f"must have the same length."
        )

    total_edit_distance = 0
    total_ref_words = 0

    for pred, ref in zip(predictions, references):
        pred_words = pred.split()
        ref_words = ref.split()
        total_edit_distance += editdistance.eval(pred_words, ref_words)
        total_ref_words += max(len(ref_words), 1)

    return total_edit_distance / max(total_ref_words, 1)


def compute_accuracy(
    predictions: list[str],
    references: list[str],
    level: str = "character",
) -> float:
    """Compute recognition accuracy.

    Args:
        predictions: Predicted text strings.
        references: Ground truth text strings.
        level: 'character' for CRA or 'word' for WRA.

    Returns:
        Accuracy value in [0, 1].
    """
    if level == "character":
        return 1.0 - compute_cer(predictions, references)
    elif level == "word":
        return 1.0 - compute_wer(predictions, references)
    else:
        raise ValueError(f"Unknown level '{level}'. Use 'character' or 'word'.")


def compute_confusion_matrix(
    predictions: list[str],
    references: list[str],
    alphabet: Optional[list[str]] = None,
) -> dict[str, dict[str, int]]:
    """Compute character-level confusion matrix.

    Aligns predicted and reference characters using edit distance alignment
    and counts substitution errors.

    Args:
        predictions: Predicted text strings.
        references: Ground truth text strings.
        alphabet: Optional character list to restrict analysis.

    Returns:
        Nested dict: confusion[true_char][pred_char] = count.
    """
    confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for pred, ref in zip(predictions, references):
        # Simple alignment: iterate through characters
        # For a more accurate alignment, use dynamic programming
        aligned_pairs = _align_sequences(pred, ref)
        for ref_char, pred_char in aligned_pairs:
            if alphabet and ref_char not in alphabet:
                continue
            confusion[ref_char][pred_char] += 1

    return dict(confusion)


def _align_sequences(pred: str, ref: str) -> list[tuple[str, str]]:
    """Align two sequences using Needleman-Wunsch algorithm.

    Args:
        pred: Predicted sequence.
        ref: Reference sequence.

    Returns:
        List of (ref_char, pred_char) aligned pairs.
        Uses '-' for insertions/deletions.
    """
    n, m = len(ref), len(pred)

    # DP matrix
    dp = np.zeros((n + 1, m + 1), dtype=int)
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i - 1] == pred[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(
                    dp[i - 1][j],      # deletion
                    dp[i][j - 1],      # insertion
                    dp[i - 1][j - 1],  # substitution
                )

    # Traceback
    pairs: list[tuple[str, str]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and (
            ref[i - 1] == pred[j - 1] or dp[i][j] == dp[i - 1][j - 1] + 1
        ):
            pairs.append((ref[i - 1], pred[j - 1]))
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            pairs.append((ref[i - 1], "-"))
            i -= 1
        else:
            pairs.append(("-", pred[j - 1]))
            j -= 1

    pairs.reverse()
    return pairs


def per_sample_metrics(
    predictions: list[str],
    references: list[str],
    metadata: Optional[list[dict]] = None,
) -> list[dict[str, float | str]]:
    """Compute per-sample CER and WER with optional metadata.

    Args:
        predictions: Predicted texts.
        references: Reference texts.
        metadata: Optional per-sample metadata dicts.

    Returns:
        List of dicts with per-sample metrics.
    """
    results = []
    for i, (pred, ref) in enumerate(zip(predictions, references)):
        cer = editdistance.eval(pred, ref) / max(len(ref), 1)
        wer = editdistance.eval(pred.split(), ref.split()) / max(len(ref.split()), 1)

        sample = {
            "index": i,
            "prediction": pred,
            "reference": ref,
            "cer": cer,
            "wer": wer,
            "correct": pred == ref,
        }

        if metadata and i < len(metadata):
            sample.update(metadata[i])

        results.append(sample)

    return results


def metrics_by_group(
    per_sample: list[dict[str, float | str]],
    group_key: str = "document_type",
) -> dict[str, dict[str, float]]:
    """Compute aggregate metrics grouped by a metadata field.

    Args:
        per_sample: Per-sample metrics from per_sample_metrics().
        group_key: Metadata key to group by.

    Returns:
        Dict mapping group values to aggregate metrics.
    """
    groups: dict[str, list[dict]] = defaultdict(list)
    for sample in per_sample:
        group = str(sample.get(group_key, "unknown"))
        groups[group].append(sample)

    result = {}
    for group, samples in groups.items():
        cers = [s["cer"] for s in samples]
        wers = [s["wer"] for s in samples]
        result[group] = {
            "count": len(samples),
            "mean_cer": float(np.mean(cers)),
            "std_cer": float(np.std(cers)),
            "mean_wer": float(np.mean(wers)),
            "std_wer": float(np.std(wers)),
            "accuracy": sum(1 for s in samples if s["correct"]) / len(samples),
        }

    return result
