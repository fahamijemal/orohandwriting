"""CRNN (Convolutional Recurrent Neural Network) for handwriting recognition.

Architecture: CNN backbone (VGG-style or ResNet-18) -> Map-to-Sequence ->
Bidirectional LSTM -> Fully Connected output layer.

Trained with CTC (Connectionist Temporal Classification) loss for
sequence-to-sequence learning without explicit character segmentation.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig


class VGGBackbone(nn.Module):
    """VGG-style CNN backbone for feature extraction.

    Extracts spatial features from text line images and reduces height
    to 1 while preserving width (temporal dimension) for RNN input.

    Args:
        in_channels: Number of input channels (1 for grayscale).
        cfg: Configuration for layer specifications.
    """

    def __init__(self, in_channels: int = 1, cfg: Optional[DictConfig | dict] = None):
        super().__init__()
        cfg = cfg or {}

        channels = cfg.get("channels", [64, 128, 256, 256, 512, 512, 512])
        batch_norm = cfg.get("batch_norm", True)
        dropout = cfg.get("dropout", 0.2)

        # Pool configurations: (kernel, stride) or None for no pooling
        # Designed to reduce H from 64 to 1 while keeping W reasonable
        pool_configs = [
            (2, 2),     # 64 -> 32, W/2
            (2, 2),     # 32 -> 16, W/4
            (2, 1),     # 16 -> 8,  W/4 (only reduce height)
            (2, 1),     # 8 -> 4,   W/4
            None,
            None,
            None,
        ]

        layers: list[nn.Module] = []
        prev_channels = in_channels

        for i, out_ch in enumerate(channels):
            # Conv layer
            layers.append(nn.Conv2d(prev_channels, out_ch, kernel_size=3, padding=1))
            if batch_norm:
                layers.append(nn.BatchNorm2d(out_ch))
            layers.append(nn.ReLU(inplace=True))

            # Pooling
            if i < len(pool_configs) and pool_configs[i] is not None:
                pk, ps = pool_configs[i]
                layers.append(nn.MaxPool2d(kernel_size=(pk, pk), stride=(ps, ps)))

            # Dropout after certain layers
            if dropout > 0 and i >= 4:
                layers.append(nn.Dropout2d(dropout))

            prev_channels = out_ch

        # Final adaptive pool to ensure H=1
        layers.append(nn.AdaptiveAvgPool2d((1, None)))

        self.features = nn.Sequential(*layers)
        self.output_channels = channels[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features.

        Args:
            x: Input images (B, C, H, W).

        Returns:
            Feature maps (B, channels, 1, W').
        """
        return self.features(x)


class ResNetBackbone(nn.Module):
    """ResNet-18 based backbone for feature extraction.

    Uses pretrained ResNet-18 with modifications for single-channel
    input and appropriate output dimensions.

    Args:
        in_channels: Number of input channels.
        pretrained: Whether to use ImageNet pretrained weights.
    """

    def __init__(self, in_channels: int = 1, pretrained: bool = True):
        super().__init__()
        import torchvision.models as models

        resnet = models.resnet18(
            weights=models.ResNet18_Weights.DEFAULT if pretrained else None
        )

        # Modify first conv for single-channel input
        self.conv1 = nn.Conv2d(
            in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        if pretrained and in_channels == 1:
            # Average the pretrained weights across RGB channels
            self.conv1.weight.data = resnet.conv1.weight.data.mean(dim=1, keepdim=True)

        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4

        # Adaptive pool to get H=1
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, None))
        self.output_channels = 512

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.adaptive_pool(x)
        return x


class CRNN(nn.Module):
    """Complete CRNN model for handwriting recognition.

    Combines a CNN backbone for spatial feature extraction with
    bidirectional LSTM layers for sequence modeling and a linear
    output head for character classification.

    Args:
        num_classes: Number of output classes (alphabet size + CTC blank).
        cfg: Model configuration dictionary.
    """

    def __init__(self, num_classes: int, cfg: Optional[DictConfig | dict] = None):
        super().__init__()
        cfg = cfg or {}
        model_cfg = cfg.get("model", cfg)

        self.num_classes = num_classes

        # CNN Backbone
        backbone_type = model_cfg.get("backbone", "vgg")
        cnn_cfg = model_cfg.get("cnn", {})

        if backbone_type == "vgg":
            self.backbone = VGGBackbone(in_channels=1, cfg=cnn_cfg)
        elif backbone_type == "resnet18":
            self.backbone = ResNetBackbone(in_channels=1, pretrained=True)
        else:
            raise ValueError(f"Unknown backbone '{backbone_type}'")

        cnn_output_channels = self.backbone.output_channels

        # RNN layers
        rnn_cfg = model_cfg.get("rnn", {})
        rnn_type = rnn_cfg.get("type", "lstm")
        hidden_size = rnn_cfg.get("hidden_size", 256)
        num_layers = rnn_cfg.get("num_layers", 2)
        bidirectional = rnn_cfg.get("bidirectional", True)
        rnn_dropout = rnn_cfg.get("dropout", 0.3)

        rnn_cls = nn.LSTM if rnn_type == "lstm" else nn.GRU

        self.rnn = rnn_cls(
            input_size=cnn_output_channels,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=rnn_dropout if num_layers > 1 else 0,
        )

        rnn_output_size = hidden_size * (2 if bidirectional else 1)

        # Output head
        head_cfg = model_cfg.get("head", {})
        head_dropout = head_cfg.get("dropout", 0.3)

        self.dropout = nn.Dropout(head_dropout)
        self.fc = nn.Linear(rnn_output_size, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input images (B, 1, H, W).

        Returns:
            Log probabilities (T, B, num_classes) for CTC loss.
        """
        # CNN: (B, 1, H, W) -> (B, C, 1, W')
        conv = self.backbone(x)

        # Map to sequence: (B, C, 1, W') -> (B, W', C)
        b, c, h, w = conv.size()
        assert h == 1, f"Expected height=1 after CNN, got {h}"
        seq = conv.squeeze(2).permute(0, 2, 1)  # (B, W', C)

        # RNN: (B, W', C) -> (B, W', hidden*2)
        rnn_out, _ = self.rnn(seq)

        # Output: (B, W', hidden*2) -> (B, W', num_classes)
        output = self.dropout(rnn_out)
        output = self.fc(output)

        # Transpose to (T, B, num_classes) for CTC loss
        output = output.permute(1, 0, 2)

        # Apply log softmax
        output = F.log_softmax(output, dim=2)

        return output

    def get_sequence_length(self, input_width: int) -> int:
        """Estimate the output sequence length given input image width.

        This depends on the backbone's downsampling factor.

        Args:
            input_width: Width of the input image.

        Returns:
            Approximate output sequence length.
        """
        # Create a dummy input to compute actual output size
        dummy = torch.zeros(1, 1, 64, input_width)
        with torch.no_grad():
            out = self.backbone(dummy)
        return out.shape[-1]
