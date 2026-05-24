"""Small CNN classifier for MNIST.

Architecture:
    Conv(1->32, 3x3) -> ReLU -> Conv(32->64, 3x3) -> ReLU -> MaxPool(2)
    -> Dropout(0.25) -> Flatten -> Linear(->128) -> ReLU -> Dropout(0.5)
    -> Linear(->10)

The network outputs raw logits (no softmax); use nn.CrossEntropyLoss, which
applies log-softmax internally.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SmallCNN(nn.Module):
    """A compact two-conv-layer CNN for 28x28 single-channel images."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3),   # 28x28 -> 26x26
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3),  # 26x26 -> 24x24
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                   # 24x24 -> 12x12
            nn.Dropout(0.25),
        )
        # After the conv stack: 64 channels x 12 x 12 = 9216 features.
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 12 * 12, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)
