"""Correctness tests for the adversarial attacks and structural project checks.

These run on a tiny randomly-initialized model and synthetic data, so they are
fast and require NO trained checkpoint or MNIST download. Run with:

    pytest tests/ -v
"""

from __future__ import annotations

import os
import sys

import torch

# Make src/ importable regardless of where pytest is invoked from.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from attacks import fgsm, mi_fgsm, pgd  # noqa: E402
from model import SmallCNN  # noqa: E402

torch.manual_seed(0)

EPS = 0.3
ATOL = 1e-5  # tolerance for float clipping comparisons


def _fixture():
    """A small model + a batch of fake MNIST-shaped images in [0, 1]."""
    model = SmallCNN()
    model.eval()
    x = torch.rand(8, 1, 28, 28)  # already in [0, 1]
    y = torch.randint(0, 10, (8,))
    return model, x, y


# --------------------------------------------------------------------------- #
# Attack correctness                                                          #
# --------------------------------------------------------------------------- #
def test_fgsm_respects_eps_and_range():
    model, x, y = _fixture()
    x_adv = fgsm(model, x, y, EPS)
    assert x_adv.shape == x.shape
    # L-inf bound and pixel range.
    assert (x_adv - x).abs().max().item() <= EPS + ATOL
    assert x_adv.min().item() >= -ATOL and x_adv.max().item() <= 1 + ATOL


def test_fgsm_is_single_step_magnitude():
    """Away from the [0,1] boundary, every pixel moves by exactly eps or 0.

    A pixel stays put only where the loss gradient (hence its sign) is exactly
    zero; everywhere else FGSM's single step has magnitude eps. The largest move
    must equal eps -- a multi-step attack would be the only way to exceed it.
    """
    model, _, y = _fixture()
    x = torch.full((8, 1, 28, 28), 0.5)  # interior point, no clipping at [0,1]
    x_adv = fgsm(model, x, y, EPS)
    diff = (x_adv - x).abs()
    # Each pixel moved by either 0 or exactly eps.
    is_zero = diff < ATOL
    is_eps = (diff - EPS).abs() < ATOL
    assert torch.all(is_zero | is_eps)
    # ...and at least some pixel actually moved the full eps.
    assert abs(diff.max().item() - EPS) < ATOL


def test_pgd_and_ifgsm_respect_eps_ball():
    model, x, y = _fixture()
    for random_start in (True, False):
        x_adv = pgd(model, x, y, EPS, alpha=EPS / 10, steps=10,
                    random_start=random_start)
        assert (x_adv - x).abs().max().item() <= EPS + ATOL
        assert x_adv.min().item() >= -ATOL and x_adv.max().item() <= 1 + ATOL


def test_ifgsm_is_deterministic_pgd_is_not():
    """random_start=False is reproducible; random_start=True should differ."""
    model, x, y = _fixture()
    a = pgd(model, x, y, EPS, alpha=EPS / 10, steps=5, random_start=False)
    b = pgd(model, x, y, EPS, alpha=EPS / 10, steps=5, random_start=False)
    assert torch.allclose(a, b)

    torch.manual_seed(1)
    c = pgd(model, x, y, EPS, alpha=EPS / 10, steps=5, random_start=True)
    torch.manual_seed(2)
    d = pgd(model, x, y, EPS, alpha=EPS / 10, steps=5, random_start=True)
    assert not torch.allclose(c, d)


def test_mi_fgsm_respects_eps_ball():
    model, x, y = _fixture()
    x_adv = mi_fgsm(model, x, y, EPS, alpha=EPS / 10, steps=10, decay=1.0)
    assert (x_adv - x).abs().max().item() <= EPS + ATOL
    assert x_adv.min().item() >= -ATOL and x_adv.max().item() <= 1 + ATOL


def test_attacks_increase_loss():
    """A successful untargeted attack should raise CrossEntropy loss vs clean."""
    model, x, y = _fixture()
    loss_fn = torch.nn.CrossEntropyLoss()
    with torch.no_grad():
        clean_loss = loss_fn(model(x), y).item()
    for name, x_adv in {
        "fgsm": fgsm(model, x, y, EPS),
        "ifgsm": pgd(model, x, y, EPS, EPS / 10, 10, random_start=False),
        "mifgsm": mi_fgsm(model, x, y, EPS, EPS / 10, 10),
    }.items():
        with torch.no_grad():
            adv_loss = loss_fn(model(x_adv), y).item()
        assert adv_loss >= clean_loss, f"{name} did not increase loss"


def test_zero_eps_is_noop_for_fgsm():
    model, x, y = _fixture()
    x_adv = fgsm(model, x, y, 0.0)
    assert torch.allclose(x_adv, x, atol=ATOL)


# --------------------------------------------------------------------------- #
# Structural / project-layout checks                                          #
# --------------------------------------------------------------------------- #
def test_expected_files_exist():
    for rel in [
        "README.md",
        "requirements.txt",
        ".gitignore",
        "src/model.py",
        "src/train.py",
        "src/attacks.py",
        "src/evaluate.py",
        "checkpoints/.gitkeep",
        "results/.gitkeep",
    ]:
        assert os.path.exists(os.path.join(ROOT, rel)), f"missing {rel}"


def test_model_output_shape():
    model, x, _ = _fixture()
    out = model(x)
    assert out.shape == (8, 10)  # logits, no softmax


def test_gitignore_covers_data_and_checkpoints():
    with open(os.path.join(ROOT, ".gitignore")) as f:
        content = f.read()
    assert "data/" in content
    assert "checkpoints/*.pt" in content
    assert ".gitkeep" in content
