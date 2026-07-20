"""
Single-Image Inference for CRNN Handwriting Recognition
========================================================
Load a trained checkpoint + vocabulary, preprocess a word image,
and print the predicted text.

Usage:
    python predict.py --model checkpoints/best_model.pt --image path/to/word.png
"""

import os
import argparse
import torch
import numpy as np
from PIL import Image

from model import CRNN
from dataset import Vocabulary


# ---------------------------------------------------------------------------
# Preprocessing (identical to HandwritingDataset.__getitem__)
# ---------------------------------------------------------------------------
def preprocess_image(image_path, img_height=32, img_width=128):
    """
    Load a single word image and prepare it for the CRNN.

    Returns:
        FloatTensor [1, 1, img_height, img_width]
    """
    img = Image.open(image_path).convert("L")

    # Resize to target height, preserving aspect ratio
    w, h = img.size
    new_w = max(1, int(w * img_height / h))
    new_w = min(new_w, img_width)
    img = img.resize((new_w, img_height), Image.BILINEAR)

    # Pad to target width (right-pad with white)
    padded = Image.new("L", (img_width, img_height), 255)
    padded.paste(img, (0, 0))

    # To tensor [1, 1, H, W]
    arr = np.array(padded, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)

    return tensor


# ---------------------------------------------------------------------------
# Greedy decode (standalone version for single-image use)
# ---------------------------------------------------------------------------
def greedy_decode(log_probs, vocab):
    """
    Greedy CTC decoding for a single sample.

    Args:
        log_probs : [T, 1, C]
        vocab     : Vocabulary

    Returns:
        str — decoded text
    """
    _, max_indices = log_probs.max(dim=2)   # [T, 1]
    max_indices = max_indices.squeeze(1)    # [T]

    chars = []
    prev = -1
    for idx in max_indices:
        idx = idx.item()
        if idx != 0 and idx != prev:
            chars.append(idx)
        prev = idx

    return vocab.decode(chars)


# ---------------------------------------------------------------------------
# Predict
# ---------------------------------------------------------------------------
def predict(image_path, model, vocab, device, img_height=32, img_width=128):
    """Run inference on a single word image and return the predicted string."""
    model.eval()
    image = preprocess_image(image_path, img_height, img_width).to(device)

    with torch.no_grad():
        log_probs = model(image)   # [T, 1, C]

    return greedy_decode(log_probs, vocab)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="CRNN Handwriting Recognition — Inference"
    )
    parser.add_argument("--model", type=str, required=True,
                        help="Path to model checkpoint (best_model.pt)")
    parser.add_argument("--vocab", type=str, default=None,
                        help="Path to vocab.txt (defaults to same dir as model)")
    parser.add_argument("--image", type=str, required=True,
                        help="Path to a word image (PNG/JPG)")
    args = parser.parse_args()

    # Device
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    # Load checkpoint
    checkpoint = torch.load(args.model, map_location=device, weights_only=True)
    img_height = checkpoint.get("img_height", 32)
    img_width = checkpoint.get("img_width", 128)
    vocab_size = checkpoint["vocab_size"]

    # Load vocabulary
    vocab_path = args.vocab or os.path.join(
        os.path.dirname(args.model), "vocab.txt"
    )
    if not os.path.exists(vocab_path):
        raise FileNotFoundError(
            f"Vocabulary file not found at '{vocab_path}'. "
            f"Pass --vocab explicitly."
        )
    vocab = Vocabulary.load(vocab_path)

    # Build and load model
    model = CRNN(num_classes=vocab_size, img_height=img_height).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    # Predict
    text = predict(args.image, model, vocab, device, img_height, img_width)
    print(f"Predicted: '{text}'")


if __name__ == "__main__":
    main()
