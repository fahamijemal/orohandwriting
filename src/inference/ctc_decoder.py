"""CTC decoding algorithms: greedy and beam search.

Converts raw CTC output (log probabilities over time steps) into
text sequences by collapsing repeated characters and removing blanks.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Optional

import torch
import numpy as np

from src.alphabet import QubeeAlphabet, get_alphabet


def greedy_decode(
    log_probs: torch.Tensor | np.ndarray,
    alphabet: Optional[QubeeAlphabet] = None,
) -> list[str]:
    """Greedy (best path) CTC decoding.

    Takes the most probable character at each time step, then collapses
    consecutive duplicates and removes blanks.

    Args:
        log_probs: Log probabilities (T, B, C) or (T, C) for single sample.
        alphabet: Alphabet for index-to-character mapping.

    Returns:
        List of decoded text strings (one per batch element).
    """
    alphabet = alphabet or get_alphabet()

    if isinstance(log_probs, np.ndarray):
        log_probs = torch.from_numpy(log_probs)

    if log_probs.dim() == 2:
        log_probs = log_probs.unsqueeze(1)  # (T, 1, C)

    # Get best path: argmax at each time step
    _, max_indices = log_probs.max(dim=2)  # (T, B)

    results: list[str] = []
    for b in range(max_indices.size(1)):
        indices = max_indices[:, b].cpu().tolist()
        text = alphabet.ctc_decode(indices)
        results.append(text)

    return results


def beam_search_decode(
    log_probs: torch.Tensor | np.ndarray,
    alphabet: Optional[QubeeAlphabet] = None,
    beam_width: int = 10,
    lm_scorer: Optional[object] = None,
    lm_weight: float = 0.3,
) -> list[list[tuple[str, float]]]:
    """Beam search CTC decoding with optional language model rescoring.

    Maintains multiple hypothesis beams and expands them at each time
    step, keeping the top-k beams by accumulated probability.

    Args:
        log_probs: Log probabilities (T, B, C) or (T, C).
        alphabet: Alphabet for decoding.
        beam_width: Number of beams to maintain.
        lm_scorer: Optional language model with a .score(text) method.
        lm_weight: Weight for language model scores in beam ranking.

    Returns:
        For each batch element: list of (text, score) tuples sorted by
        decreasing score.
    """
    alphabet = alphabet or get_alphabet()

    if isinstance(log_probs, np.ndarray):
        log_probs = torch.from_numpy(log_probs)

    if log_probs.dim() == 2:
        log_probs = log_probs.unsqueeze(1)

    T, B, C = log_probs.shape
    blank_idx = alphabet.blank_idx

    all_results: list[list[tuple[str, float]]] = []

    for b in range(B):
        # Beams: dict mapping (prefix_text, last_char) -> log_prob
        # We track two versions of each prefix:
        #   - ending in blank
        #   - ending in non-blank character
        beams: dict[str, dict[str, float]] = defaultdict(
            lambda: {"blank": float("-inf"), "non_blank": float("-inf")}
        )
        beams[""]["blank"] = 0.0

        for t in range(T):
            new_beams: dict[str, dict[str, float]] = defaultdict(
                lambda: {"blank": float("-inf"), "non_blank": float("-inf")}
            )

            # Get top-k characters at this time step for pruning
            probs_t = log_probs[t, b].cpu()
            top_values, top_indices = probs_t.topk(min(beam_width * 2, C))

            for prefix, scores in beams.items():
                prob_total = _log_add(scores["blank"], scores["non_blank"])

                if prob_total < float("-inf") + 1:
                    continue

                for k in range(len(top_indices)):
                    c_idx = top_indices[k].item()
                    c_prob = top_values[k].item()

                    if c_idx == blank_idx:
                        # Extending with blank
                        new_val = prob_total + c_prob
                        new_beams[prefix]["blank"] = _log_add(
                            new_beams[prefix]["blank"], new_val
                        )
                    else:
                        c_char = alphabet.get_char(c_idx) or ""

                        # Check if same as last character
                        if prefix and prefix[-len(c_char):] == c_char:
                            # Same character: only extend from blank path
                            new_val = scores["blank"] + c_prob
                            new_prefix = prefix + c_char
                            new_beams[new_prefix]["non_blank"] = _log_add(
                                new_beams[new_prefix]["non_blank"], new_val
                            )
                            # Also allow collapsing (same char from non-blank)
                            new_beams[prefix]["non_blank"] = _log_add(
                                new_beams[prefix]["non_blank"],
                                scores["non_blank"] + c_prob,
                            )
                        else:
                            # Different character
                            new_prefix = prefix + c_char
                            new_val = prob_total + c_prob
                            new_beams[new_prefix]["non_blank"] = _log_add(
                                new_beams[new_prefix]["non_blank"], new_val
                            )

            # Prune beams
            scored_beams = []
            for prefix, scores in new_beams.items():
                total = _log_add(scores["blank"], scores["non_blank"])
                scored_beams.append((prefix, scores, total))

            scored_beams.sort(key=lambda x: x[2], reverse=True)
            beams = defaultdict(
                lambda: {"blank": float("-inf"), "non_blank": float("-inf")}
            )
            for prefix, scores, _ in scored_beams[:beam_width]:
                beams[prefix] = scores

        # Final scoring with optional LM
        final_beams: list[tuple[str, float]] = []
        for prefix, scores in beams.items():
            acoustic_score = _log_add(scores["blank"], scores["non_blank"])

            if lm_scorer is not None and hasattr(lm_scorer, "score"):
                lm_score = lm_scorer.score(prefix)
                total_score = acoustic_score + lm_weight * lm_score
            else:
                total_score = acoustic_score

            final_beams.append((prefix, total_score))

        final_beams.sort(key=lambda x: x[1], reverse=True)
        all_results.append(final_beams)

    return all_results


def _log_add(a: float, b: float) -> float:
    """Numerically stable log addition: log(exp(a) + exp(b))."""
    if a == float("-inf"):
        return b
    if b == float("-inf"):
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))
