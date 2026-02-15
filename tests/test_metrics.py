"""Tests for evaluation metrics."""

import pytest

from src.evaluation.metrics import (
    compute_accuracy,
    compute_cer,
    compute_confusion_matrix,
    compute_wer,
    metrics_by_group,
    per_sample_metrics,
)


class TestCER:
    def test_perfect_match(self):
        preds = ["hello", "world"]
        refs = ["hello", "world"]
        assert compute_cer(preds, refs) == 0.0

    def test_complete_mismatch(self):
        preds = ["xyz"]
        refs = ["abc"]
        # Edit distance = 3, ref length = 3
        assert compute_cer(preds, refs) == 1.0

    def test_partial_match(self):
        preds = ["helo"]
        refs = ["hello"]
        # Edit distance = 1, ref length = 5
        cer = compute_cer(preds, refs)
        assert abs(cer - 0.2) < 1e-6

    def test_empty_reference(self):
        preds = ["abc"]
        refs = [""]
        # Should handle gracefully (ref length = max(0, 1) = 1)
        cer = compute_cer(preds, refs)
        assert cer > 0

    def test_mismatched_lengths(self):
        with pytest.raises(ValueError):
            compute_cer(["a", "b"], ["a"])


class TestWER:
    def test_perfect_match(self):
        preds = ["hello world"]
        refs = ["hello world"]
        assert compute_wer(preds, refs) == 0.0

    def test_one_word_error(self):
        preds = ["hello earth"]
        refs = ["hello world"]
        # 1 word substitution / 2 words = 0.5
        assert abs(compute_wer(preds, refs) - 0.5) < 1e-6

    def test_multiple_samples(self):
        preds = ["the cat", "a dog"]
        refs = ["the cat", "a cat"]
        wer = compute_wer(preds, refs)
        # First: 0 errors, Second: 1 error / 2 words total ref = 4 words
        assert 0 < wer < 1


class TestAccuracy:
    def test_character_accuracy(self):
        preds = ["hello"]
        refs = ["hello"]
        assert compute_accuracy(preds, refs, level="character") == 1.0

    def test_word_accuracy(self):
        preds = ["hello world"]
        refs = ["hello world"]
        assert compute_accuracy(preds, refs, level="word") == 1.0


class TestConfusionMatrix:
    def test_basic_confusion(self):
        preds = ["ab"]
        refs = ["ac"]
        confusion = compute_confusion_matrix(preds, refs)
        assert isinstance(confusion, dict)

    def test_perfect_match(self):
        preds = ["abc"]
        refs = ["abc"]
        confusion = compute_confusion_matrix(preds, refs)
        # All diagonal entries should match
        for char in "abc":
            assert confusion.get(char, {}).get(char, 0) > 0


class TestPerSampleMetrics:
    def test_basic(self):
        preds = ["hello", "world"]
        refs = ["hello", "world"]
        results = per_sample_metrics(preds, refs)
        assert len(results) == 2
        assert results[0]["cer"] == 0.0
        assert results[0]["correct"] is True

    def test_with_metadata(self):
        preds = ["hello"]
        refs = ["hello"]
        meta = [{"document_type": "transcript"}]
        results = per_sample_metrics(preds, refs, metadata=meta)
        assert results[0]["document_type"] == "transcript"


class TestMetricsByGroup:
    def test_grouping(self):
        samples = [
            {"cer": 0.1, "wer": 0.2, "correct": False, "document_type": "A"},
            {"cer": 0.0, "wer": 0.0, "correct": True, "document_type": "A"},
            {"cer": 0.3, "wer": 0.4, "correct": False, "document_type": "B"},
        ]
        groups = metrics_by_group(samples, "document_type")
        assert "A" in groups
        assert "B" in groups
        assert groups["A"]["count"] == 2
        assert groups["B"]["count"] == 1
