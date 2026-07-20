"""
Training Pipeline for CRNN Handwriting Recognition
====================================================
- CTC loss with automatic MPS → CPU fallback
- Greedy decoding with CER / WER metrics
- ReduceLROnPlateau scheduler + best-model checkpointing
- Gradient clipping for training stability

Usage:
    python train.py --data_dir data/synthetic --epochs 50
"""

import os
import argparse
import time
import torch
import torch.nn as nn

from dataset import get_dataloaders, Vocabulary
from model import CRNN


# ---------------------------------------------------------------------------
# Decoding
# ---------------------------------------------------------------------------
def greedy_decode(log_probs, vocab):
    """
    Greedy CTC decoding: argmax → collapse consecutive duplicates → drop blanks.

    Args:
        log_probs : [T, B, C] log-probability tensor
        vocab     : Vocabulary instance

    Returns:
        list[str] of length B
    """
    _, max_indices = log_probs.max(dim=2)     # [T, B]
    max_indices = max_indices.permute(1, 0)   # [B, T]

    decoded = []
    for seq in max_indices:
        chars = []
        prev = -1
        for idx in seq:
            idx = idx.item()
            if idx != 0 and idx != prev:      # not blank, not repeat
                chars.append(idx)
            prev = idx
        decoded.append(vocab.decode(chars))

    return decoded


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def levenshtein(a: str, b: str) -> int:
    """Compute the Levenshtein (edit) distance between two strings."""
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            temp = dp[j]
            if a[i - 1] == b[j - 1]:
                dp[j] = prev
            else:
                dp[j] = 1 + min(prev, dp[j], dp[j - 1])
            prev = temp
    return dp[n]


def compute_cer(predicted: str, target: str) -> float:
    """Character Error Rate = edit_distance / len(target)."""
    if len(target) == 0:
        return 1.0 if len(predicted) > 0 else 0.0
    return levenshtein(predicted, target) / len(target)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train_one_epoch(model, dataloader, optimizer, criterion, device):
    """Train for one epoch. Returns average CTC loss."""
    model.train()
    total_loss = 0.0
    n_batches = 0

    for images, targets, target_lengths, input_lengths in dataloader:
        images = images.to(device)

        # Forward
        log_probs = model(images)  # [T, B, C] on device

        # CTC loss — seamless MPS fallback
        try:
            loss = criterion(log_probs, targets, input_lengths, target_lengths)
        except RuntimeError:
            # nn.CTCLoss may not be supported on MPS — compute on CPU
            loss = criterion(
                log_probs.cpu(), targets.cpu(),
                input_lengths.cpu(), target_lengths.cpu(),
            )

        if torch.isinf(loss) or torch.isnan(loss):
            continue

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
@torch.no_grad()
def validate(model, dataloader, criterion, vocab, device):
    """
    Validate and return (avg_loss, CER, WER, predictions, ground_truths).
    """
    model.eval()
    total_loss = 0.0
    total_cer = 0.0
    n_correct = 0
    n_samples = 0
    n_batches = 0

    all_preds = []
    all_gts = []

    for images, targets, target_lengths, input_lengths in dataloader:
        images = images.to(device)
        log_probs = model(images)

        # Loss
        try:
            loss = criterion(log_probs, targets, input_lengths, target_lengths)
        except RuntimeError:
            loss = criterion(
                log_probs.cpu(), targets.cpu(),
                input_lengths.cpu(), target_lengths.cpu(),
            )
        if not (torch.isinf(loss) or torch.isnan(loss)):
            total_loss += loss.item()
            n_batches += 1

        # Decode
        preds = greedy_decode(log_probs, vocab)

        # Recover ground-truth strings from flat label tensor
        offset = 0
        for i, length in enumerate(target_lengths):
            gt_indices = targets[offset: offset + length].tolist()
            gt_text = vocab.decode(gt_indices)
            pred_text = preds[i]

            all_preds.append(pred_text)
            all_gts.append(gt_text)

            total_cer += compute_cer(pred_text, gt_text)
            if pred_text == gt_text:
                n_correct += 1
            n_samples += 1
            offset += length

    avg_loss = total_loss / max(n_batches, 1)
    avg_cer = total_cer / max(n_samples, 1)
    wer = 1.0 - (n_correct / max(n_samples, 1))

    return avg_loss, avg_cer, wer, all_preds, all_gts


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Train CRNN for Handwriting Recognition"
    )
    parser.add_argument("--data_dir", type=str, default="data/synthetic")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--img_height", type=int, default=32)
    parser.add_argument("--img_width", type=int, default=128)
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    args = parser.parse_args()

    # ── Device ─────────────────────────────────────────────────────────
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Device : MPS (Apple Silicon GPU)")
    else:
        device = torch.device("cpu")
        print("Device : CPU")

    # ── Data ───────────────────────────────────────────────────────────
    print(f"\nLoading data from '{args.data_dir}' ...")
    train_loader, val_loader, test_loader, vocab = get_dataloaders(
        args.data_dir,
        img_height=args.img_height,
        img_width=args.img_width,
        batch_size=args.batch_size,
    )

    # ── Model ──────────────────────────────────────────────────────────
    num_classes = len(vocab)
    model = CRNN(num_classes=num_classes, img_height=args.img_height).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nModel  : CRNN  |  {num_classes} classes  |  "
          f"{total_params:,} parameters")

    # ── Loss / Optimiser / Scheduler ───────────────────────────────────
    criterion = nn.CTCLoss(blank=0, reduction="mean", zero_infinity=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=5, factor=0.5,
    )

    # ── Checkpointing ──────────────────────────────────────────────────
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    vocab_path = os.path.join(args.checkpoint_dir, "vocab.txt")
    vocab.save(vocab_path)
    print(f"Vocab  : saved to '{vocab_path}'")

    best_val_loss = float("inf")

    # ── Training loop ──────────────────────────────────────────────────
    sep = "=" * 70
    print(f"\n{sep}")
    print(f"  Training for {args.epochs} epochs  |  batch_size={args.batch_size}  "
          f"|  lr={args.lr}")
    print(f"{sep}\n")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, device
        )

        val_loss, val_cer, val_wer, preds, gts = validate(
            model, val_loader, criterion, vocab, device
        )

        scheduler.step(val_loss)
        lr = optimizer.param_groups[0]["lr"]
        elapsed = time.time() - t0

        print(
            f"Epoch {epoch:3d}/{args.epochs}  │  "
            f"Train {train_loss:.4f}  │  "
            f"Val {val_loss:.4f}  │  "
            f"CER {val_cer:.4f}  │  "
            f"WER {val_wer:.4f}  │  "
            f"LR {lr:.1e}  │  "
            f"{elapsed:.1f}s"
        )

        # Sample predictions every 5 epochs
        if epoch % 5 == 0 and preds:
            print("  Samples:")
            for i in range(min(5, len(preds))):
                mark = "✓" if preds[i] == gts[i] else "✗"
                print(f"    {mark}  '{gts[i]}' → '{preds[i]}'")

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            ckpt_path = os.path.join(args.checkpoint_dir, "best_model.pt")
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": val_loss,
                    "val_cer": val_cer,
                    "val_wer": val_wer,
                    "vocab_size": num_classes,
                    "img_height": args.img_height,
                    "img_width": args.img_width,
                },
                ckpt_path,
            )
            print(f"  ✓ Best model saved (val_loss={val_loss:.4f})")

    # ── Final test evaluation ──────────────────────────────────────────
    print(f"\n{sep}")
    print("  Final Test Evaluation")
    print(f"{sep}")

    test_loss, test_cer, test_wer, preds, gts = validate(
        model, test_loader, criterion, vocab, device
    )
    print(f"  Loss : {test_loss:.4f}")
    print(f"  CER  : {test_cer:.4f}")
    print(f"  WER  : {test_wer:.4f}")
    print(f"\n  Sample predictions:")
    for i in range(min(10, len(preds))):
        mark = "✓" if preds[i] == gts[i] else "✗"
        print(f"    {mark}  '{gts[i]}' → '{preds[i]}'")


if __name__ == "__main__":
    main()
