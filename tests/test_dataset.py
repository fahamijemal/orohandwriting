"""Tests for dataset classes and data utilities."""

import csv
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from src.alphabet import QubeeAlphabet, get_alphabet
from src.data.augmentation import get_train_transform, get_val_transform
from src.data.synthetic import SyntheticDataGenerator, generate_random_text, render_text_image
from src.data.utils import collate_fn_ctc


class TestAlphabet:
    def test_create_alphabet(self):
        alphabet = QubeeAlphabet()
        assert len(alphabet) > 30  # At least 26 letters + special tokens

    def test_encode_decode(self):
        alphabet = get_alphabet()
        text = "barnoota"
        encoded = alphabet.encode(text)
        decoded = alphabet.decode(encoded)
        assert decoded == text

    def test_encode_with_space(self):
        alphabet = get_alphabet()
        text = "mana barnootaa"
        encoded = alphabet.encode(text)
        decoded = alphabet.decode(encoded)
        assert decoded == text

    def test_digraph_encoding(self):
        alphabet = get_alphabet()
        # 'sh' should be encoded as a single token
        text = "ishee"
        encoded = alphabet.encode(text)
        decoded = alphabet.decode(encoded)
        assert decoded == text

    def test_ctc_decode(self):
        alphabet = get_alphabet()
        text = "abc"
        encoded = alphabet.encode(text)
        # Simulate CTC output with repeats and blanks
        ctc_output = [
            encoded[0], encoded[0],  # 'a' repeated
            alphabet.blank_idx,       # blank
            encoded[1],              # 'b'
            alphabet.blank_idx,
            encoded[2], encoded[2],  # 'c' repeated
        ]
        decoded = alphabet.ctc_decode(ctc_output)
        assert decoded == text

    def test_unknown_char(self):
        alphabet = get_alphabet()
        encoded = alphabet.encode("abc@xyz")
        # '@' should be encoded as UNK
        assert alphabet.unk_idx in encoded

    def test_num_classes(self):
        alphabet = get_alphabet()
        assert alphabet.num_classes > 0
        assert alphabet.num_classes == len(alphabet)


class TestSynthetic:
    def test_generate_random_text(self):
        text = generate_random_text(min_words=3, max_words=5)
        words = text.split()
        assert 3 <= len(words) <= 5

    def test_render_text_image(self):
        img = render_text_image("test text", image_height=64)
        assert img.shape[0] == 64
        assert img.dtype == np.uint8

    def test_synthetic_generator(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            generator = SyntheticDataGenerator(output_dir=tmpdir)
            labels_path = generator.generate(num_samples=5, seed=42)
            assert labels_path.exists()

            # Check labels CSV
            with open(labels_path) as f:
                reader = csv.DictReader(f)
                rows = list(reader)
            assert len(rows) == 5

            # Check images exist
            for row in rows:
                img_path = Path(tmpdir) / "images" / row["image_name"]
                assert img_path.exists()


class TestAugmentation:
    def test_train_transform(self):
        transform = get_train_transform()
        img = np.full((64, 200), 200, dtype=np.uint8)
        result = transform(image=img)
        assert "image" in result
        assert result["image"].shape[0] == 64

    def test_val_transform(self):
        transform = get_val_transform()
        img = np.full((64, 200), 200, dtype=np.uint8)
        result = transform(image=img)
        assert np.array_equal(result["image"], img)


class TestCollate:
    def test_collate_fn_ctc(self):
        alphabet = get_alphabet()

        batch = [
            {
                "image": torch.rand(1, 64, 100),
                "text": "abc",
                "target": torch.LongTensor(alphabet.encode("abc")),
                "target_length": 3,
                "image_path": "test.png",
            },
            {
                "image": torch.rand(1, 64, 150),
                "text": "defg",
                "target": torch.LongTensor(alphabet.encode("defg")),
                "target_length": 4,
                "image_path": "test2.png",
            },
        ]

        collated = collate_fn_ctc(batch)
        assert collated["images"].shape[0] == 2  # batch size
        assert collated["images"].shape[2] == 64  # height
        assert collated["images"].shape[3] == 150  # padded to max width
        assert len(collated["texts"]) == 2
