"""Train the SmallCNN classifier on MNIST and save weights to checkpoints/model.pt.

Usage:
    python src/train.py [--epochs 5] [--batch-size 128] [--lr 1e-3]
"""

from __future__ import annotations

import argparse
import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Allow running both as `python src/train.py` and `python -m src.train`.
try:
    from .model import SmallCNN
    from .utils import get_device, get_mnist_loaders
except ImportError:  # pragma: no cover - direct-script fallback
    from model import SmallCNN
    from utils import get_device, get_mnist_loaders

CHECKPOINT_PATH = "checkpoints/model.pt"


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
) -> float:
    """Run one training epoch; return the mean loss over all samples."""
    model.train()
    running_loss = 0.0
    n = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * x.size(0)
        n += x.size(0)
    return running_loss / n


@torch.no_grad()
def evaluate_accuracy(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> float:
    """Return top-1 accuracy on the given loader."""
    model.eval()
    correct = 0
    total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        preds = model(x).argmax(dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)
    return correct / total


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SmallCNN on MNIST.")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--checkpoint", type=str, default=CHECKPOINT_PATH)
    args = parser.parse_args()

    device = get_device()
    print(f"Using device: {device}")

    train_loader, test_loader = get_mnist_loaders(batch_size=args.batch_size)

    model = SmallCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
        test_acc = evaluate_accuracy(model, test_loader, device)
        print(
            f"Epoch {epoch}/{args.epochs}  "
            f"train_loss={train_loss:.4f}  test_acc={test_acc * 100:.2f}%"
        )

    os.makedirs(os.path.dirname(args.checkpoint) or ".", exist_ok=True)
    torch.save(model.state_dict(), args.checkpoint)
    print(f"Saved model weights to {args.checkpoint}")


if __name__ == "__main__":
    main()
