"""
CRNN Model — CNN + Bidirectional LSTM + CTC
=============================================
VGG-style feature extractor with height-collapsing pooling,
followed by a 2-layer BiLSTM and a linear projection.

Input:  [B, 1, 32, 128]  (grayscale word images)
Output: [T, B, C]         (log-probabilities, T=32 for width=128)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CRNN(nn.Module):
    """
    Convolutional Recurrent Neural Network for text recognition.

    Architecture overview
    ---------------------
    Block 1 : Conv(1→64)   + ReLU + MaxPool(2,2)       → [B, 64,  16, 64]
    Block 2 : Conv(64→128) + ReLU + MaxPool(2,2)       → [B, 128,  8, 32]
    Block 3 : Conv→BN→ReLU→Conv→ReLU + MaxPool(2,**1**) → [B, 256,  4, 32]
    Block 4 : Conv→BN→ReLU→Conv→ReLU + MaxPool(2,**1**) → [B, 512,  2, 32]
    Block 5 : Conv(2×1)→BN→ReLU                         → [B, 512,  1, 32]
    Reshape : squeeze + permute                          → [32, B, 512]
    BiLSTM  : 2-layer, hidden=256                        → [32, B, 512]
    Linear  : 512 → num_classes                          → [32, B, num_classes]
    """

    def __init__(self, num_classes, img_height=32, lstm_hidden=256, lstm_layers=2):
        super().__init__()
        self.num_classes = num_classes

        # ── CNN Feature Extractor ──────────────────────────────────────
        self.cnn = nn.Sequential(
            # Block 1: [B,1,32,128] → [B,64,16,64]
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 2: → [B,128,8,32]
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 3: → [B,256,4,32]  (width preserved)
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),

            # Block 4: → [B,512,2,32]  (width preserved)
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),

            # Block 5: → [B,512,1,32]  (height collapsed)
            nn.Conv2d(512, 512, kernel_size=(2, 1), stride=1, padding=0),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )

        # ── Bidirectional LSTM ─────────────────────────────────────────
        self.rnn = nn.LSTM(
            input_size=512,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            bidirectional=True,
            batch_first=False,
        )

        # ── Output projection ─────────────────────────────────────────
        self.fc = nn.Linear(lstm_hidden * 2, num_classes)

    def forward(self, x):
        """
        Args:
            x: [B, 1, H, W] grayscale images (H=32, W=128 default)
        Returns:
            [T, B, num_classes] log-probabilities for CTC
        """
        # CNN
        conv = self.cnn(x)  # [B, 512, 1, W']
        b, c, h, w = conv.size()
        assert h == 1, f"CNN output height must be 1, got {h}"

        # Reshape to sequence: [B, C, W'] → [W', B, C]
        conv = conv.squeeze(2)        # [B, C, W']
        conv = conv.permute(2, 0, 1)  # [W', B, C]

        # BiLSTM
        rnn_out, _ = self.rnn(conv)   # [W', B, hidden*2]

        # Project to vocabulary
        output = self.fc(rnn_out)     # [W', B, num_classes]

        # Log-softmax (required by nn.CTCLoss)
        log_probs = F.log_softmax(output, dim=2)

        return log_probs


# ---------------------------------------------------------------------------
# Quick shape verification
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    num_classes = 80  # example vocab size
    model = CRNN(num_classes=num_classes, img_height=32)

    # Count parameters
    total = sum(p.numel() for p in model.parameters())
    print(f"CRNN parameters: {total:,}")

    # Forward pass with dummy input
    dummy = torch.randn(2, 1, 32, 128)
    out = model(dummy)
    print(f"Input:  {dummy.shape}")
    print(f"Output: {out.shape}")
    assert out.shape == (32, 2, num_classes), f"Unexpected shape: {out.shape}"
    print("✓ Shape test passed")
