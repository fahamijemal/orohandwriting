# OroHandwriting: Afaan Oromo Handwriting Recognition System

A deep learning-based handwriting recognition (OCR) system designed specifically for
Afaan Oromo text written in Qubee (Latin-based) script. Built to digitize handwritten
educational records across Ethiopian institutions.

## Features

- **Dual Model Architecture**: CRNN (CNN + BiLSTM + CTC) baseline and TrOCR
  (Transformer-based) primary model for comparison and best accuracy
- **Full Preprocessing Pipeline**: Binarization, denoising, deskewing, text line
  segmentation, and normalization for handling degraded documents
- **Synthetic Data Generation**: Bootstrap training with generated Afaan Oromo
  handwriting samples when real data is limited
- **Language Model Post-Processing**: N-gram language model and spell checking
  for improved accuracy
- **Web Application**: Upload documents and receive recognized text via a modern
  React frontend backed by a FastAPI server
- **Batch Processing**: Process multiple documents in parallel
- **Annotation Tool**: Built-in interface for creating ground truth corrections

## Project Structure

```
orohandwriting/
├── configs/          # YAML configuration files
├── data/             # Dataset storage (raw, processed, synthetic, splits)
├── src/              # Core Python package
│   ├── preprocessing/  # Image preprocessing pipeline
│   ├── data/           # Dataset classes and augmentation
│   ├── models/         # CRNN, TrOCR, segmentation, language model
│   ├── training/       # Training loop, callbacks, schedulers
│   ├── inference/      # End-to-end recognition pipeline
│   ├── evaluation/     # Metrics (CER, WER) and benchmarking
│   └── api/            # FastAPI backend
├── frontend/         # React + TypeScript web application
├── scripts/          # CLI entry points (train, evaluate, infer, etc.)
├── notebooks/        # Jupyter notebooks for exploration
└── tests/            # Unit tests
```

## Quick Start

### Prerequisites

- Python 3.9+
- CUDA-capable GPU (recommended for training)
- Node.js 18+ (for frontend)

### Installation

```bash
# Clone the repository
git clone https://github.com/fahamijemal/orohandwriting
cd orohandwriting

# Create a virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
make install

# Or install with dev tools
make dev
```

### Generate Synthetic Data

```bash
make synthetic
```

### Train a Model

```bash
# Train CRNN baseline
make train CONFIG=configs/crnn.yaml

# Train TrOCR
make train CONFIG=configs/trocr.yaml
```

### Evaluate

```bash
make evaluate CONFIG=configs/crnn.yaml CHECKPOINT=checkpoints/crnn_best.pt
```

### Run Inference

```bash
make infer IMAGE=path/to/document.jpg CHECKPOINT=checkpoints/crnn_best.pt
```

### Start the Web Application

```bash
# Terminal 1: Start API server
make api

# Terminal 2: Start frontend
make frontend-install
make frontend
```

### Docker

```bash
make docker
```

## Configuration

All hyperparameters and settings are managed via YAML configs in `configs/`:

- `default.yaml` — shared defaults (paths, preprocessing, alphabet)
- `crnn.yaml` — CRNN-specific architecture and training settings
- `trocr.yaml` — TrOCR-specific settings and fine-tuning strategy

Override any setting from the command line:

```bash
python scripts/train.py --config configs/crnn.yaml training.lr=0.0005 training.epochs=150
```

## Qubee Alphabet

The system recognizes the full Qubee character set:

- 26 basic Latin letters (A–Z, case-insensitive during recognition)
- 7 digraphs: CH, DH, NY, PH, SH, TS, ZH
- Vowel length distinctions (doubled vowels)
- Numerals 0–9
- Common punctuation

## Evaluation Metrics

| Metric | Description |
|--------|-------------|
| CER    | Character Error Rate (edit distance / reference length) |
| WER    | Word Error Rate (word-level edit distance) |
| CRA    | Character Recognition Accuracy (1 - CER) |
| WRA    | Word Recognition Accuracy (1 - WER) |

## License

MIT License. See [LICENSE](LICENSE) for details.

## Citation

If you use this system in your research, please cite:

```bibtex
@software{orohandwriting2026,
  title={OroHandwriting: Afaan Oromo Handwriting Recognition System},
  year={2026},
  url={https://github.com/fahamijemal/orohandwriting}
}
```
