"""Tests for model architectures."""

import pytest
import torch

from src.alphabet import get_alphabet
from src.models.crnn import CRNN, VGGBackbone


class TestVGGBackbone:
    def test_forward_shape(self):
        backbone = VGGBackbone(in_channels=1)
        x = torch.randn(2, 1, 64, 200)
        out = backbone(x)
        assert out.shape[0] == 2  # batch
        assert out.shape[2] == 1  # height reduced to 1
        assert out.shape[1] == backbone.output_channels

    def test_output_channels(self):
        backbone = VGGBackbone(in_channels=1)
        assert backbone.output_channels == 512


class TestCRNN:
    def test_forward_shape(self):
        alphabet = get_alphabet()
        model = CRNN(num_classes=alphabet.num_classes)
        x = torch.randn(2, 1, 64, 200)
        output = model(x)

        # Output: (T, B, num_classes) in log-softmax space
        assert output.dim() == 3
        assert output.shape[1] == 2  # batch size
        assert output.shape[2] == alphabet.num_classes

    def test_log_softmax(self):
        alphabet = get_alphabet()
        model = CRNN(num_classes=alphabet.num_classes)
        x = torch.randn(1, 1, 64, 200)
        output = model(x)

        # Log softmax: values should be <= 0
        assert (output <= 0).all()

        # Probabilities should sum to ~1
        probs = torch.exp(output)
        sums = probs.sum(dim=2)
        assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)

    def test_with_config(self):
        alphabet = get_alphabet()
        cfg = {
            "model": {
                "backbone": "vgg",
                "cnn": {"batch_norm": True, "dropout": 0.1},
                "rnn": {"hidden_size": 128, "num_layers": 1, "bidirectional": True},
                "head": {"dropout": 0.1},
            }
        }
        model = CRNN(num_classes=alphabet.num_classes, cfg=cfg)
        x = torch.randn(1, 1, 64, 200)
        output = model(x)
        assert output.shape[1] == 1
        assert output.shape[2] == alphabet.num_classes

    def test_variable_width(self):
        """CRNN should handle variable width inputs."""
        alphabet = get_alphabet()
        model = CRNN(num_classes=alphabet.num_classes)

        for w in [100, 200, 400, 800]:
            x = torch.randn(1, 1, 64, w)
            output = model(x)
            assert output.dim() == 3
            assert output.shape[1] == 1

    def test_get_sequence_length(self):
        alphabet = get_alphabet()
        model = CRNN(num_classes=alphabet.num_classes)
        seq_len = model.get_sequence_length(200)
        assert seq_len > 0

    def test_ctc_loss_compatible(self):
        """Verify model output is compatible with CTC loss."""
        alphabet = get_alphabet()
        model = CRNN(num_classes=alphabet.num_classes)
        x = torch.randn(2, 1, 64, 200)
        log_probs = model(x)

        T, B, C = log_probs.shape

        # Create dummy targets
        targets = torch.randint(1, C, (5,))  # Avoid blank=0
        target_lengths = torch.IntTensor([2, 3])
        input_lengths = torch.IntTensor([T, T])

        ctc_loss = torch.nn.CTCLoss(blank=alphabet.blank_idx)
        loss = ctc_loss(log_probs, targets, input_lengths, target_lengths)

        assert not torch.isnan(loss)
        assert not torch.isinf(loss)
