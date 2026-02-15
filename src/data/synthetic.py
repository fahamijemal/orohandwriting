"""Synthetic handwriting data generator for Afaan Oromo.

Generates synthetic text line images using TrueType fonts with
random perturbations to bootstrap model training when real
handwriting data is scarce.
"""

from __future__ import annotations

import csv
import os
import random
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont


# Common Afaan Oromo words for generating realistic text
OROMO_WORD_CORPUS = [
    # Common words
    "barnoota", "barataa", "barsiisaa", "mana", "barnootaa",
    "yunivarsitii", "kolleejjii", "digirii", "sartafikeettii", "galmee",
    # Greetings and common phrases
    "nagaa", "fayyaa", "galatoomaa", "akkam", "jirta",
    # Numbers written out
    "tokko", "lama", "sadii", "afur", "shan",
    "jaha", "torba", "saddeet", "sagal", "kudhan",
    # Educational terms
    "qormaata", "bu'aa", "qabxii", "kutaa", "damee",
    "herrega", "saayinsii", "seenaa", "afaanii", "jiograafii",
    # Administrative terms
    "maqaa", "guyyaa", "bara", "lakkoofsa", "teessoo",
    "mallattoo", "chaappaa", "ragaa", "waraqaa", "guca",
    # Verbs (various conjugations)
    "barate", "baratte", "baratan", "barsiise", "galmeesse",
    "dabarse", "argate", "xumure", "jalqabe", "raawwate",
    # Adjectives
    "gaarii", "guddaa", "xiqqaa", "haaraa", "moofaa",
    # Conjunctions and particles
    "fi", "kan", "isa", "ishee", "keenya",
    "keessan", "isaanii", "waan", "akka", "yoo",
    # More educational vocabulary
    "oggessa", "muuxannoo", "dandeettii", "beekumsa", "hubannoo",
    "iyyaafannoo", "qooda", "hirmaannaa", "galma", "karoora",
    # Common names (for realistic document generation)
    "Abdii", "Biiftuu", "Caalaa", "Dambii", "Eebbaa",
    "Fayyisaa", "Gammachuu", "Hundee", "Irreessa", "Jaalala",
]

# Common Afaan Oromo sentence patterns for educational documents
SENTENCE_TEMPLATES = [
    "Maqaa barataa {name}",
    "Lakkoofsa galmee {num}",
    "Bara barnootaa {num}",
    "Kutaa {num} damee {subject}",
    "Qabxii qormaataa {num}",
    "Guyyaa {num} bara {num}",
    "Yunivarsitii {name}",
    "Kolleejjii barsiisotaa {name}",
    "Sartafikeettii digirii jalqabaa",
    "Ragaa barnootaa kan {name}",
]


def generate_random_text(
    min_words: int = 2,
    max_words: int = 10,
    corpus: Optional[list[str]] = None,
) -> str:
    """Generate random Afaan Oromo text from word corpus.

    Args:
        min_words: Minimum number of words in generated text.
        max_words: Maximum number of words in generated text.
        corpus: Word list to sample from. Uses built-in corpus if None.

    Returns:
        Random text string.
    """
    if corpus is None:
        corpus = OROMO_WORD_CORPUS

    num_words = random.randint(min_words, max_words)
    words = random.choices(corpus, k=num_words)
    return " ".join(words)


def render_text_image(
    text: str,
    font_path: Optional[str] = None,
    font_size: int = 32,
    image_height: int = 64,
    max_width: int = 800,
    padding: int = 10,
    text_color: int = 0,
    bg_color: int = 255,
) -> NDArray[np.uint8]:
    """Render text as an image using PIL.

    Args:
        text: Text to render.
        font_path: Path to TrueType font file. Uses default if None.
        font_size: Font size in points.
        image_height: Output image height.
        max_width: Maximum output width.
        padding: Horizontal padding in pixels.
        text_color: Text grayscale value (0 = black).
        bg_color: Background grayscale value (255 = white).

    Returns:
        Grayscale image with rendered text.
    """
    # Load font
    try:
        if font_path:
            font = ImageFont.truetype(font_path, font_size)
        else:
            font = ImageFont.load_default()
    except (IOError, OSError):
        font = ImageFont.load_default()

    # Calculate text size
    dummy_img = Image.new("L", (1, 1), bg_color)
    draw = ImageDraw.Draw(dummy_img)
    bbox = draw.textbbox((0, 0), text, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]

    # Create image
    img_width = min(text_width + 2 * padding, max_width)
    img = Image.new("L", (img_width, image_height), bg_color)
    draw = ImageDraw.Draw(img)

    # Center text vertically
    y_offset = max(0, (image_height - text_height) // 2)
    draw.text((padding, y_offset), text, fill=text_color, font=font)

    return np.array(img, dtype=np.uint8)


def apply_synthetic_degradation(
    image: NDArray[np.uint8],
    noise_level: float = 0.02,
    blur_prob: float = 0.3,
    rotation_range: float = 2.0,
    stroke_width_var: float = 0.5,
) -> NDArray[np.uint8]:
    """Apply realistic degradation to a synthetic text image.

    Simulates real-world document conditions: noise, blur, slight rotation,
    uneven ink, paper texture.

    Args:
        image: Clean synthetic text image.
        noise_level: Standard deviation of Gaussian noise (fraction of 255).
        blur_prob: Probability of applying Gaussian blur.
        rotation_range: Maximum rotation in degrees.
        stroke_width_var: Variation in stroke thickness via morphology.

    Returns:
        Degraded image.
    """
    result = image.astype(np.float64)

    # Add Gaussian noise
    if noise_level > 0:
        noise = np.random.normal(0, noise_level * 255, result.shape)
        result = np.clip(result + noise, 0, 255)

    result = result.astype(np.uint8)

    # Random Gaussian blur
    if random.random() < blur_prob:
        kernel_size = random.choice([3, 5])
        result = cv2.GaussianBlur(result, (kernel_size, kernel_size), 0)

    # Slight rotation
    if rotation_range > 0:
        angle = random.uniform(-rotation_range, rotation_range)
        h, w = result.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        result = cv2.warpAffine(result, M, (w, h), borderValue=255)

    # Random morphological operation (thicken/thin strokes)
    if random.random() < 0.3:
        kernel_size = random.choice([2, 3])
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
        )
        if random.random() < 0.5:
            result = cv2.erode(result, kernel, iterations=1)
        else:
            result = cv2.dilate(result, kernel, iterations=1)

    return result


class SyntheticDataGenerator:
    """Generate synthetic Afaan Oromo handwriting samples.

    Creates text images with various fonts and degradation effects
    for training data augmentation.

    Args:
        output_dir: Directory to save generated images.
        fonts_dir: Directory containing TrueType font files.
        image_height: Target image height.
        max_width: Maximum image width.
        corpus: Word list for text generation.
    """

    def __init__(
        self,
        output_dir: str | Path,
        fonts_dir: Optional[str | Path] = None,
        image_height: int = 64,
        max_width: int = 800,
        corpus: Optional[list[str]] = None,
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.image_height = image_height
        self.max_width = max_width
        self.corpus = corpus or OROMO_WORD_CORPUS

        # Discover available fonts
        self.font_paths: list[str] = []
        if fonts_dir and Path(fonts_dir).exists():
            for ext in ("*.ttf", "*.otf", "*.TTF", "*.OTF"):
                self.font_paths.extend(
                    str(p) for p in Path(fonts_dir).glob(ext)
                )

        # Also try system fonts
        system_font_dirs = [
            "/usr/share/fonts",
            "/usr/local/share/fonts",
            os.path.expanduser("~/.fonts"),
        ]
        for font_dir in system_font_dirs:
            if Path(font_dir).exists():
                for ext in ("*.ttf", "*.otf"):
                    self.font_paths.extend(
                        str(p) for p in Path(font_dir).rglob(ext)
                    )

    def generate(
        self,
        num_samples: int = 10000,
        min_words: int = 2,
        max_words: int = 10,
        degrade: bool = True,
        seed: Optional[int] = None,
    ) -> Path:
        """Generate synthetic dataset.

        Args:
            num_samples: Number of samples to generate.
            min_words: Minimum words per sample.
            max_words: Maximum words per sample.
            degrade: Apply synthetic degradation.
            seed: Random seed for reproducibility.

        Returns:
            Path to the generated labels CSV file.
        """
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        images_dir = self.output_dir / "images"
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_path = self.output_dir / "labels.csv"

        with open(labels_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["image_name", "text"])

            for i in range(num_samples):
                # Generate random text
                text = generate_random_text(
                    min_words=min_words,
                    max_words=max_words,
                    corpus=self.corpus,
                )

                # Pick random font
                font_path = random.choice(self.font_paths) if self.font_paths else None
                font_size = random.randint(24, 40)

                # Render text
                image = render_text_image(
                    text=text,
                    font_path=font_path,
                    font_size=font_size,
                    image_height=self.image_height,
                    max_width=self.max_width,
                )

                # Apply degradation
                if degrade:
                    image = apply_synthetic_degradation(image)

                # Save
                image_name = f"synth_{i:06d}.png"
                cv2.imwrite(str(images_dir / image_name), image)
                writer.writerow([image_name, text])

        return labels_path
