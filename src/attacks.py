"""White-box, untargeted, L-infinity adversarial attacks on MNIST.

All attacks:
  * operate on inputs in the [0, 1] pixel range,
  * clip the adversarial example back into [0, 1] after every perturbation,
  * are bounded so that ||x_adv - x||_inf <= eps,
  * maximize the classification loss w.r.t. the true labels (untargeted).

Each function takes (model, x, y, eps, ...) and returns x_adv (detached).
Implemented from scratch -- no external attack libraries.
"""

from __future__ import annotations

import torch
import torch.nn as nn

_loss_fn = nn.CrossEntropyLoss()


def _loss_grad(
    model: nn.Module, x: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    """Compute d(loss)/dx for the current point, with a fresh graph.

    `x` is cloned and marked as requiring grad so the caller's tensor is left
    untouched and no stale gradients leak between iterations.
    """
    x = x.clone().detach().requires_grad_(True)
    logits = model(x)
    loss = _loss_fn(logits, y)
    # No optimizer here; grad flows only into x.
    grad = torch.autograd.grad(loss, x)[0]
    return grad


def fgsm(
    model: nn.Module, x: torch.Tensor, y: torch.Tensor, eps: float
) -> torch.Tensor:
    """Fast Gradient Sign Method (Goodfellow et al., 2015) -- single step.

        x_adv = clip(x + eps * sign(grad_x loss), 0, 1)
    """
    model.eval()
    grad = _loss_grad(model, x, y)
    x_adv = x + eps * grad.sign()
    return torch.clamp(x_adv, 0.0, 1.0).detach()


def pgd(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    eps: float,
    alpha: float,
    steps: int,
    random_start: bool = True,
) -> torch.Tensor:
    """Projected Gradient Descent / Iterative-FGSM (Madry et al., 2018).

    Iterative FGSM with projection back into the eps-ball around the original
    `x` after every step:

        x_{t+1} = clip_[0,1]( proj_eps( x_t + alpha * sign(grad) ) )

    random_start=True  -> PGD   (start from x + Uniform(-eps, eps), then clip)
    random_start=False -> I-FGSM (start from the clean x)
    """
    model.eval()
    x_orig = x.clone().detach()

    if random_start:
        noise = torch.empty_like(x_orig).uniform_(-eps, eps)
        x_adv = torch.clamp(x_orig + noise, 0.0, 1.0).detach()
    else:
        x_adv = x_orig.clone().detach()

    for _ in range(steps):
        grad = _loss_grad(model, x_adv, y)
        x_adv = x_adv + alpha * grad.sign()
        # Project back into the L-inf eps-ball around x_orig, then into [0, 1].
        x_adv = torch.clamp(x_adv, x_orig - eps, x_orig + eps)
        x_adv = torch.clamp(x_adv, 0.0, 1.0).detach()

    return x_adv


def mi_fgsm(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    eps: float,
    alpha: float,
    steps: int,
    decay: float = 1.0,
) -> torch.Tensor:
    """Momentum Iterative FGSM (Dong et al., 2018).

    Like I-FGSM but the gradient direction is smoothed with an accumulated
    momentum term (gradients L1-normalized before accumulation):

        g_{t+1}   = decay * g_t + grad / ||grad||_1
        x_{t+1}   = clip_[0,1]( proj_eps( x_t + alpha * sign(g_{t+1}) ) )
    """
    model.eval()
    x_orig = x.clone().detach()
    x_adv = x_orig.clone().detach()
    momentum = torch.zeros_like(x_orig)

    for _ in range(steps):
        grad = _loss_grad(model, x_adv, y)
        # L1-normalize the gradient per sample so the step scale is consistent.
        flat = grad.reshape(grad.shape[0], -1)
        l1 = flat.abs().sum(dim=1).clamp_min(1e-12)
        l1 = l1.view(-1, *([1] * (grad.dim() - 1)))
        momentum = decay * momentum + grad / l1

        x_adv = x_adv + alpha * momentum.sign()
        x_adv = torch.clamp(x_adv, x_orig - eps, x_orig + eps)
        x_adv = torch.clamp(x_adv, 0.0, 1.0).detach()

    return x_adv
