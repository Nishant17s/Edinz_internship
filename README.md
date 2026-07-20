<p align="center">
  <h1 align="center">✍️ Handwritten Text Recognition (OCR)</h1>
  <p align="center">
    <strong>CRNN Architecture · CNN + BiLSTM + CTC Loss · PyTorch</strong>
  </p>
  <p align="center">
    <a href="#-quickstart"><img src="https://img.shields.io/badge/python-3.9+-blue?logo=python&logoColor=white" alt="Python"></a>
    <a href="#-quickstart"><img src="https://img.shields.io/badge/PyTorch-2.0+-ee4c2c?logo=pytorch&logoColor=white" alt="PyTorch"></a>
    <a href="#-apple-silicon-optimization"><img src="https://img.shields.io/badge/Apple_Silicon-MPS-black?logo=apple&logoColor=white" alt="Apple Silicon"></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="License"></a>
  </p>
</p>

---

A deep learning system that recognizes **handwritten words from scanned images**, going beyond simple digit recognition. Built with a **Convolutional Recurrent Neural Network (CRNN)** that combines the spatial feature extraction power of CNNs with the sequential modeling capability of Bidirectional LSTMs, trained end-to-end with CTC Loss.

<p align="center">
  <img src="assets/sample_grid.png" alt="Sample synthetic handwriting images" width="500">
  <br>
  <em>Sample synthetic training data — words rendered with varied fonts, rotation, noise & blur</em>
</p>

## 📋 Table of Contents

- [Highlights](#-highlights)
- [Architecture](#-architecture)
- [Project Structure](#-project-structure)
- [Quickstart](#-quickstart)
- [Apple Silicon Optimization](#-apple-silicon-optimization)
- [Training](#-training)
- [Inference](#-inference)
- [Using Custom Data](#-using-custom-data)
- [Results](#-results)
- [Technical Details](#-technical-details)

## ✨ Highlights

- **End-to-end trainable** — no character-level segmentation needed, thanks to CTC Loss
- **Self-contained** — includes a synthetic data generator, so you can train immediately with zero external downloads
- **Apple Silicon native** — fully optimized for MPS (Metal Performance Shaders) backend with automatic CPU fallback for CTC
- **Production-ready pipeline** — vocabulary persistence, model checkpointing, CLI inference, CER/WER metrics
- **Modular design** — swap in any dataset (IAM, custom scans) by just providing `images/` + `labels.txt`

## 🏗 Architecture

The CRNN processes a word image through three stages:

```
┌─────────────────────────────────────────────────────────────────┐
│                    CRNN Architecture                            │
│                                                                 │
│  Input Image [B, 1, 32, 128]                                   │
│       │                                                         │
│       ▼                                                         │
│  ┌─────────────────────────────────────────┐                    │
│  │         CNN Feature Extractor           │                    │
│  │  (VGG-style, 5 blocks, 8 conv layers)   │                    │
│  │                                         │                    │
│  │  Block 1: Conv→ReLU→Pool(2×2)          │ Height ÷2, Width ÷2│
│  │  Block 2: Conv→ReLU→Pool(2×2)          │ Height ÷2, Width ÷2│
│  │  Block 3: Conv→BN→ReLU→Conv→Pool(2×1)  │ Height ÷2, Width ×1│
│  │  Block 4: Conv→BN→ReLU→Conv→Pool(2×1)  │ Height ÷2, Width ×1│
│  │  Block 5: Conv(2×1)→BN→ReLU            │ Height → 1         │
│  └─────────────────────────────────────────┘                    │
│       │  Feature Maps [B, 512, 1, 32]                           │
│       ▼                                                         │
│  ┌─────────────────────────────────────────┐                    │
│  │      Sequence Modeling (BiLSTM)         │                    │
│  │  2-layer Bidirectional LSTM             │                    │
│  │  Input: 512  |  Hidden: 256 per dir     │                    │
│  └─────────────────────────────────────────┘                    │
│       │  Sequence [32, B, 512]                                  │
│       ▼                                                         │
│  ┌─────────────────────────────────────────┐                    │
│  │        CTC Decoder                      │                    │
│  │  Linear(512 → num_classes)              │                    │
│  │  LogSoftmax → Greedy Decode             │                    │
│  └─────────────────────────────────────────┘                    │
│       │                                                         │
│       ▼                                                         │
│  Predicted Text: "hello"                                        │
└─────────────────────────────────────────────────────────────────┘
```

> **Key Design**: `MaxPool(2×1)` in blocks 3–4 halves the **height** while **preserving the width** (temporal axis). This gives CTC 32 timesteps to decode from, even for long words.

**Model Stats**: ~8.2M parameters

## 📁 Project Structure

```
handwriting-ocr/
├── generate_synthetic_data.py   # Synthetic handwriting dataset generator
├── dataset.py                   # Vocabulary + Dataset + DataLoader factory
├── model.py                     # CRNN architecture definition
├── train.py                     # Training loop with validation & checkpointing
├── predict.py                   # Single-image inference CLI
├── requirements.txt             # Python dependencies
├── assets/                      # README images
│   └── sample_grid.png
├── data/synthetic/              # (generated) Training data
│   ├── images/                  #   Word-level PNG images
│   └── labels.txt               #   filename<TAB>label mappings
└── checkpoints/                 # (generated) Saved models
    ├── best_model.pt            #   Best model weights
    └── vocab.txt                #   Character vocabulary
```

## 🚀 Quickstart

### 1. Clone & Install

```bash
git clone https://github.com/Nishant17s/Edinz_internship.git
cd Edinz_internship
pip install -r requirements.txt
```

### 2. Generate Synthetic Training Data

```bash
python generate_synthetic_data.py --num_samples 5000
```

This creates **5,000 word images** using system fonts with random rotation, noise, and blur — no downloads needed.

### 3. Train the Model

```bash
python train.py --data_dir data/synthetic --epochs 50
```

### 4. Predict on an Image

```bash
python predict.py --model checkpoints/best_model.pt --image path/to/word.png
# Output: Predicted: 'hello'
```

## 🍎 Apple Silicon Optimization

This project is specifically optimized for Apple Silicon Macs (M1/M2/M3/M4/M5):

| Optimization | Details |
|---|---|
| **MPS Backend** | All models and tensors run on Metal Performance Shaders GPU |
| **CTC CPU Fallback** | `nn.CTCLoss` automatically falls back to CPU if MPS throws errors, then backpropagates seamlessly |
| **Memory Safety** | `num_workers=0` prevents memory duplication; `pin_memory=False` (MPS doesn't benefit from pinning) |
| **Batch Size** | Capped at 32 to fit comfortably in 16GB unified memory |

```python
# Automatic device selection
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# Seamless CTC fallback
try:
    loss = criterion(log_probs, targets, input_lengths, target_lengths)
except RuntimeError:
    loss = criterion(log_probs.cpu(), targets.cpu(),
                     input_lengths.cpu(), target_lengths.cpu())
loss.backward()  # autograd traces back to MPS tensors
```

## 🏋️ Training

### Command-Line Options

```bash
python train.py \
    --data_dir data/synthetic \
    --epochs 50 \
    --batch_size 32 \
    --lr 0.001 \
    --img_height 32 \
    --img_width 128 \
    --checkpoint_dir checkpoints
```

| Argument | Default | Description |
|---|---|---|
| `--data_dir` | `data/synthetic` | Path to dataset directory |
| `--epochs` | `50` | Number of training epochs |
| `--batch_size` | `32` | Batch size (cap for 16GB RAM) |
| `--lr` | `0.001` | Initial learning rate |
| `--img_height` | `32` | Input image height |
| `--img_width` | `128` | Input image width (padded) |
| `--checkpoint_dir` | `checkpoints` | Where to save models |

### Training Features

- **Optimizer**: Adam with default betas
- **LR Scheduler**: `ReduceLROnPlateau` (patience=5, factor=0.5) — halves LR when validation loss plateaus
- **Gradient Clipping**: Max norm = 5.0 for training stability
- **Metrics**: CTC Loss, Character Error Rate (CER), Word Error Rate (WER)
- **Checkpointing**: Automatically saves the best model based on validation loss
- **Sample Predictions**: Prints decoded samples every 5 epochs

### Example Output

```
Device : MPS (Apple Silicon GPU)

Loading data from 'data/synthetic' ...
Dataset : 5000 samples, 47 classes (incl. blank)
  Train : 4000  |  Val : 500  |  Test : 500

Model  : CRNN  |  47 classes  |  8,205,103 parameters

======================================================================
  Training for 50 epochs  |  batch_size=32  |  lr=0.001
======================================================================

Epoch   1/50  │  Train 3.7155  │  Val 3.4615  │  CER 0.9502  │  WER 1.0000  │  20.5s
  ✓ Best model saved (val_loss=3.4615)
Epoch   2/50  │  Train 3.0090  │  Val 3.1208  │  CER 0.8363  │  WER 1.0000  │  20.5s
  ✓ Best model saved (val_loss=3.1208)
...
```

## 🔮 Inference

```bash
python predict.py --model checkpoints/best_model.pt --image word.png
```

| Argument | Required | Description |
|---|---|---|
| `--model` | ✅ | Path to trained checkpoint |
| `--image` | ✅ | Path to a word image (PNG/JPG) |
| `--vocab` | ❌ | Path to vocab.txt (auto-detected from model dir) |

## 📂 Using Custom Data

You can train on **any** handwriting dataset. Just organize your data as:

```
your_data/
├── images/
│   ├── img001.png
│   ├── img002.png
│   └── ...
└── labels.txt
```

Where `labels.txt` is tab-separated:
```
img001.png	hello
img002.png	world
img003.png	Python
```

Then train:
```bash
python train.py --data_dir your_data/ --epochs 50
```

The vocabulary is built automatically from all unique characters in the labels.

### Using the IAM Handwriting Database

1. Register at [IAM Handwriting Database](https://fki.tic.heia-fr.ch/databases/iam-handwriting-database)
2. Download `words.tgz` and `words.txt`
3. Convert to the `images/` + `labels.txt` format above
4. Train with `--data_dir path/to/iam_data/`

## 📊 Results

### Training Progress (3-epoch verification run)

| Epoch | Train Loss | Val Loss | CER ↓ | WER ↓ | Time/epoch |
|---|---|---|---|---|---|
| 1 | 3.7155 | 3.4615 | 0.9502 | 1.0000 | ~20s |
| 2 | 3.0090 | 3.1208 | 0.8363 | 1.0000 | ~20s |
| 3 | 2.6000 | 3.9708 | 0.8592 | 1.0000 | ~20s |

> **Note**: CTC models typically need 30–50 epochs to produce accurate word predictions. The loss curve shows clear learning after just 3 epochs. Run the full 50-epoch training for convergence.

### Metrics Explained

| Metric | What it Measures |
|---|---|
| **CTC Loss** | Negative log-likelihood of the correct label sequence |
| **CER** | Character Error Rate — edit distance / target length (lower is better) |
| **WER** | Word Error Rate — fraction of incorrectly predicted words (lower is better) |

## 🔧 Technical Details

### Preprocessing Pipeline

1. **Grayscale conversion** — reduces input from 3 channels to 1
2. **Aspect-ratio-preserving resize** — scales to height=32, variable width
3. **Width padding** — right-pads with white (255) to width=128
4. **Normalization** — pixel values scaled to [0, 1]

### Synthetic Data Generator

Generates realistic-looking word images using:
- **18 macOS system fonts** (serif, sans-serif, handwriting-style)
- **Random rotation** (±3°)
- **Gaussian noise** (σ = 2–8)
- **Occasional blur** (30% probability, radius 0.3–0.8)
- **Variable background** (shade 220–255) and **ink shade** (0–60)
- **~600 word vocabulary** covering common English words, mixed case, and digits

### CTC Decoding

**Greedy decoding** is used:
1. Take `argmax` at each timestep
2. Collapse consecutive duplicate predictions
3. Remove blank tokens
4. Map remaining indices to characters

---

## 🛠 Requirements

- Python 3.9+
- PyTorch 2.0+ (with MPS support for Apple Silicon)
- NumPy
- Pillow

## 📄 License

This project is developed as part of the **Edinz Internship Program**.

---

<p align="center">
  Built with ❤️ using PyTorch · Optimized for Apple Silicon
</p>
 
