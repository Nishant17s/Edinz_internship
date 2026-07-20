"""
Dataset & Vocabulary for Handwritten Text Recognition
======================================================
- Vocabulary: char ↔ index mapping with CTC blank at index 0.
- HandwritingDataset: loads images + labels, preprocesses to fixed size.
- get_dataloaders: builds train / val / test splits and DataLoaders.

Expected data layout:
    data_dir/
        images/        ← word-level PNG images
        labels.txt     ← "filename<TAB>label" per line
"""

import os
import random
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from PIL import Image


# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------
class Vocabulary:
    """
    Bidirectional character ↔ index mapping.

    Index 0 is reserved for the CTC <BLANK> token.
    Real characters are indexed starting from 1.
    """

    def __init__(self):
        self.char_to_idx: dict[str, int] = {}
        self.idx_to_char: dict[int, str] = {}

    def build(self, texts: list[str]):
        """Build vocabulary from an iterable of label strings."""
        chars = sorted(set(ch for text in texts for ch in text))
        self.char_to_idx = {c: i + 1 for i, c in enumerate(chars)}
        self.idx_to_char = {i + 1: c for i, c in enumerate(chars)}

    def encode(self, text: str) -> list[int]:
        """Convert a string to a list of indices (skips unknown chars)."""
        return [self.char_to_idx[c] for c in text if c in self.char_to_idx]

    def decode(self, indices: list[int]) -> str:
        """Convert a list of indices back to a string (ignores blanks)."""
        return "".join(self.idx_to_char.get(i, "") for i in indices if i != 0)

    def __len__(self) -> int:
        """Total number of classes including the blank token."""
        return len(self.char_to_idx) + 1  # +1 for blank at index 0

    # -- Persistence ---------------------------------------------------------
    def save(self, path: str):
        """Save vocabulary to a text file."""
        with open(path, "w") as f:
            for char, idx in sorted(self.char_to_idx.items(), key=lambda x: x[1]):
                # Use repr() so whitespace / special chars are unambiguous
                f.write(f"{idx}\t{repr(char)}\n")

    @classmethod
    def load(cls, path: str) -> "Vocabulary":
        """Load vocabulary from a previously saved text file."""
        vocab = cls()
        with open(path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                idx_str, char_repr = line.split("\t", 1)
                idx = int(idx_str)
                char = eval(char_repr)  # safe: file was written by save()
                vocab.char_to_idx[char] = idx
                vocab.idx_to_char[idx] = char
        return vocab


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class HandwritingDataset(Dataset):
    """
    PyTorch Dataset for word-level handwriting images.

    Each sample returns:
        image      : FloatTensor [1, img_height, img_width]  (normalised 0-1)
        label      : IntTensor   [label_length]               (encoded chars)
        label_len  : int                                       (label length)
    """

    def __init__(self, samples, vocab, img_height=32, img_width=128):
        """
        Args:
            samples:    list of (image_path, label_text) tuples.
            vocab:      Vocabulary instance.
            img_height: target height after resize.
            img_width:  target width after padding/cropping.
        """
        self.samples = samples
        self.vocab = vocab
        self.img_height = img_height
        self.img_width = img_width

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label_text = self.samples[idx]

        # ── Load & preprocess ──────────────────────────────────────────
        img = Image.open(img_path).convert("L")  # grayscale

        # Resize to target height, preserving aspect ratio
        w, h = img.size
        new_w = max(1, int(w * self.img_height / h))
        new_w = min(new_w, self.img_width)  # cap at max width
        img = img.resize((new_w, self.img_height), Image.BILINEAR)

        # Pad to target width (right-pad with white)
        padded = Image.new("L", (self.img_width, self.img_height), 255)
        padded.paste(img, (0, 0))

        # To tensor [1, H, W], normalised to [0, 1]
        arr = np.array(padded, dtype=np.float32) / 255.0
        img_tensor = torch.from_numpy(arr).unsqueeze(0)  # [1, H, W]

        # ── Encode label ───────────────────────────────────────────────
        encoded = self.vocab.encode(label_text)
        label_tensor = torch.IntTensor(encoded)

        return img_tensor, label_tensor, len(encoded)

    # ── Collate function ───────────────────────────────────────────────
    @staticmethod
    def collate_fn(batch):
        """
        Custom collate for CTC training.

        Returns:
            images        : FloatTensor  [B, 1, H, W]
            labels        : IntTensor    [sum(label_lengths)]  (flat concat)
            label_lengths : IntTensor    [B]
            input_lengths : IntTensor    [B]  (CNN output seq length, constant)
        """
        images, labels, label_lengths = zip(*batch)

        images = torch.stack(images, dim=0)                # [B, 1, H, W]
        labels = torch.cat(labels, dim=0)                  # [total_chars]
        label_lengths = torch.IntTensor(label_lengths)     # [B]

        # The CNN output sequence length is 32 for width=128 input.
        # This constant is derived from the architecture's downsampling.
        batch_size = images.size(0)
        input_lengths = torch.full(
            (batch_size,), fill_value=32, dtype=torch.int32
        )

        return images, labels, label_lengths, input_lengths


# ---------------------------------------------------------------------------
# DataLoader factory
# ---------------------------------------------------------------------------
def get_dataloaders(data_dir, img_height=32, img_width=128, batch_size=32,
                    seed=42):
    """
    Read labels.txt, build vocab, split 80/10/10, return DataLoaders.

    Args:
        data_dir:   directory containing images/ and labels.txt.
        img_height: resize target height.
        img_width:  padded target width.
        batch_size: DataLoader batch size.
        seed:       random seed for the split.

    Returns:
        (train_loader, val_loader, test_loader, vocab)
    """
    labels_path = os.path.join(data_dir, "labels.txt")
    images_dir = os.path.join(data_dir, "images")

    # ── Read samples ───────────────────────────────────────────────────
    samples = []
    with open(labels_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t", 1)
            if len(parts) != 2:
                continue
            filename, label = parts
            img_path = os.path.join(images_dir, filename)
            if os.path.exists(img_path) and label:
                samples.append((img_path, label))

    if not samples:
        raise FileNotFoundError(
            f"No valid samples found in '{data_dir}'. "
            f"Run generate_synthetic_data.py first."
        )

    # ── Build vocabulary ───────────────────────────────────────────────
    vocab = Vocabulary()
    vocab.build([label for _, label in samples])

    print(f"Dataset : {len(samples)} samples, "
          f"{len(vocab)} classes (incl. blank)")

    # ── Random 80 / 10 / 10 split ─────────────────────────────────────
    random.seed(seed)
    indices = list(range(len(samples)))
    random.shuffle(indices)

    n = len(samples)
    n_train = int(0.8 * n)
    n_val = int(0.1 * n)

    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train + n_val]
    test_idx = indices[n_train + n_val:]

    train_samples = [samples[i] for i in train_idx]
    val_samples = [samples[i] for i in val_idx]
    test_samples = [samples[i] for i in test_idx]

    print(f"  Train : {len(train_samples)}  |  "
          f"Val : {len(val_samples)}  |  "
          f"Test : {len(test_samples)}")

    # ── Create DataLoaders ─────────────────────────────────────────────
    loader_kwargs = dict(
        num_workers=0,       # prevent memory duplication on macOS
        pin_memory=False,    # MPS does not benefit from pinned memory
        collate_fn=HandwritingDataset.collate_fn,
    )

    train_loader = DataLoader(
        HandwritingDataset(train_samples, vocab, img_height, img_width),
        batch_size=batch_size, shuffle=True, **loader_kwargs,
    )
    val_loader = DataLoader(
        HandwritingDataset(val_samples, vocab, img_height, img_width),
        batch_size=batch_size, shuffle=False, **loader_kwargs,
    )
    test_loader = DataLoader(
        HandwritingDataset(test_samples, vocab, img_height, img_width),
        batch_size=batch_size, shuffle=False, **loader_kwargs,
    )

    return train_loader, val_loader, test_loader, vocab
