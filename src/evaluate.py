"""Evaluate the trained model's clean accuracy and robustness to attacks.

For each attack in {FGSM, I-FGSM, PGD, MI-FGSM} and each eps in {0.1, 0.2, 0.3}
we generate adversarial examples for the full MNIST test set and report the
Attack Success Rate (ASR):

    ASR = (# originally-correct samples now misclassified)
          / (# originally-correct samples)

Results are printed and written to results/results.json and results/results.md.

Usage:
    python src/evaluate.py [--checkpoint checkpoints/model.pt] [--batch-size 256]
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Callable

import torch
from torch.utils.data import DataLoader

try:
    from .attacks import fgsm, mi_fgsm, pgd
    from .model import SmallCNN
    from .utils import get_device, get_mnist_loaders
except ImportError:  # pragma: no cover - direct-script fallback
    from attacks import fgsm, mi_fgsm, pgd
    from model import SmallCNN
    from utils import get_device, get_mnist_loaders

EPSILONS = [0.1, 0.2, 0.3]
RESULTS_JSON = "results/results.json"
RESULTS_MD = "results/results.md"

# An attack here is a closure: (model, x, y, eps) -> x_adv. PGD/I-FGSM/MI-FGSM
# hyperparameters (alpha, steps, decay) are baked in per the assignment spec.
AttackFn = Callable[[torch.nn.Module, torch.Tensor, torch.Tensor, float], torch.Tensor]


def build_attacks(steps: int = 40) -> dict[str, AttackFn]:
    """Return the attack name -> callable(model, x, y, eps) mapping.

    `steps` controls the iteration count for I-FGSM and PGD (lower = faster /
    cooler on CPU). MI-FGSM stays at 10 steps per the assignment spec.
    """
    return {
        "FGSM": lambda m, x, y, eps: fgsm(m, x, y, eps),
        # I-FGSM = PGD without random start. alpha = eps/10.
        "I-FGSM": lambda m, x, y, eps: pgd(
            m, x, y, eps, alpha=eps / 10, steps=steps, random_start=False
        ),
        # PGD with random start. alpha = eps/10.
        "PGD": lambda m, x, y, eps: pgd(
            m, x, y, eps, alpha=eps / 10, steps=steps, random_start=True
        ),
        # MI-FGSM: alpha = eps/10, steps = 10, decay = 1.0.
        "MI-FGSM": lambda m, x, y, eps: mi_fgsm(
            m, x, y, eps, alpha=eps / 10, steps=10, decay=1.0
        ),
    }


@torch.no_grad()
def clean_accuracy(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    max_batches: int | None = None,
) -> float:
    """Top-1 accuracy on clean test data (optionally on the first N batches)."""
    model.eval()
    correct = 0
    total = 0
    for i, (x, y) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        correct += (model(x).argmax(dim=1) == y).sum().item()
        total += y.size(0)
    return correct / total


def attack_success_rate(
    model: torch.nn.Module,
    attack: AttackFn,
    eps: float,
    loader: DataLoader,
    device: torch.device,
    max_batches: int | None = None,
) -> float:
    """Fraction of originally-correct samples that the attack flips to wrong.

    If `max_batches` is set, only the first N batches of the loader are used --
    a representative subset that keeps CPU runtime (and heat) bounded.
    """
    model.eval()
    originally_correct = 0
    flipped = 0

    for i, (x, y) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        x, y = x.to(device), y.to(device)

        # Predictions on clean inputs (no grad needed).
        with torch.no_grad():
            clean_pred = model(x).argmax(dim=1)
        correct_mask = clean_pred == y
        if correct_mask.sum().item() == 0:
            continue

        # Only attack the samples the model already gets right -- those are the
        # denominator of ASR. Attacking the rest cannot change the numerator.
        xc = x[correct_mask]
        yc = y[correct_mask]

        x_adv = attack(model, xc, yc, eps)
        with torch.no_grad():
            adv_pred = model(x_adv).argmax(dim=1)

        originally_correct += correct_mask.sum().item()
        flipped += (adv_pred != yc).sum().item()

    return flipped / originally_correct if originally_correct else 0.0


def write_markdown(clean_acc: float, table: dict[str, dict[str, float]]) -> str:
    """Render the results as a markdown table string."""
    header = "| Attack | " + " | ".join(f"eps={e}" for e in EPSILONS) + " |"
    sep = "| --- " * (len(EPSILONS) + 1) + "|"
    lines = [
        "# Adversarial Attack Results",
        "",
        f"**Clean test accuracy:** {clean_acc * 100:.2f}%",
        "",
        "Attack Success Rate (ASR) = fraction of originally-correct test samples "
        "that become misclassified.",
        "",
        header,
        sep,
    ]
    for attack_name, per_eps in table.items():
        row = [attack_name] + [f"{per_eps[str(e)] * 100:.2f}%" for e in EPSILONS]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate model robustness.")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/model.pt")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="Evaluate on only the first N test batches (subset). Omit for full set.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=40,
        help="Iteration count for I-FGSM and PGD (lower = faster/cooler on CPU).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=max(1, (os.cpu_count() or 2) // 2),
        help="Cap PyTorch CPU threads so the run can't pin every core and overheat.",
    )
    args = parser.parse_args()

    # Bound CPU usage: by default PyTorch grabs every core (100% on all of them),
    # which freezes/overheats laptops during the heavy attack loop.
    torch.set_num_threads(args.threads)
    print(f"Limiting PyTorch to {args.threads} CPU thread(s)")

    device = get_device()
    print(f"Using device: {device}")
    if args.max_batches is not None:
        print(
            f"Subset mode: first {args.max_batches} batches "
            f"(~{args.max_batches * args.batch_size} images), PGD steps={args.steps}"
        )

    _, test_loader = get_mnist_loaders(batch_size=args.batch_size, train_shuffle=False)

    model = SmallCNN().to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()

    clean_acc = clean_accuracy(model, test_loader, device, max_batches=args.max_batches)
    print(f"\nClean test accuracy: {clean_acc * 100:.2f}%\n")

    attacks = build_attacks(steps=args.steps)
    # Nested dict {attack: {eps(str): asr}}; eps stringified for clean JSON keys.
    table: dict[str, dict[str, float]] = {name: {} for name in attacks}

    for name, attack in attacks.items():
        for eps in EPSILONS:
            asr = attack_success_rate(
                model, attack, eps, test_loader, device, max_batches=args.max_batches
            )
            table[name][str(eps)] = asr
            print(f"{name:8s}  eps={eps:<4}  ASR={asr * 100:6.2f}%")

    # Console summary table.
    print("\n=== Attack Success Rate (%) ===")
    header = f"{'Attack':8s} " + " ".join(f"eps={e:<5}" for e in EPSILONS)
    print(header)
    for name in attacks:
        row = f"{name:8s} " + " ".join(
            f"{table[name][str(e)] * 100:8.2f}" for e in EPSILONS
        )
        print(row)

    # Persist structured + human-readable results.
    os.makedirs("results", exist_ok=True)
    payload = {"clean_accuracy": clean_acc, "asr": table}
    with open(RESULTS_JSON, "w") as f:
        json.dump(payload, f, indent=2)
    with open(RESULTS_MD, "w") as f:
        f.write(write_markdown(clean_acc, table))
    print(f"\nSaved {RESULTS_JSON} and {RESULTS_MD}")


if __name__ == "__main__":
    main()
