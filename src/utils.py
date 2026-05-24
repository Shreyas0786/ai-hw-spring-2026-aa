"""Shared helpers: device selection and MNIST data loading."""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def get_device() -> torch.device:
    """Pick the best available device: CUDA > MPS (Apple) > CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_mnist_loaders(
    batch_size: int = 128,
    data_dir: str = "./data",
    train_shuffle: bool = True,
) -> tuple[DataLoader, DataLoader]:
    """Return (train_loader, test_loader) for MNIST.

    Pixels are scaled to [0, 1] via ToTensor() with NO mean/std normalization:
    adversarial attacks operate directly in pixel space, so keeping the data in
    [0, 1] makes the L-infinity budget epsilon directly interpretable.
    """
    # ToTensor() already maps uint8 [0, 255] -> float [0, 1].
    transform = transforms.ToTensor()

    train_ds = datasets.MNIST(data_dir, train=True, download=True, transform=transform)
    test_ds = datasets.MNIST(data_dir, train=False, download=True, transform=transform)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=train_shuffle)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader
