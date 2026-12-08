"""Alignment diagnostics between an inner (proxy) loss and the outer (task) loss.

rho   cosine between the gradients of the two losses w.r.t. the deltas at a point
beta  least-squares slope through the origin of task-loss decrease against
      proxy-loss decrease along an adaptation trajectory (PrimeTTT, Fig. 1a)

rho > 0 and beta > 0 mean that minimising the proxy also lowers the task loss.
Ported from the D1 diagnostic (bci.adapt.ttt_diagnostic) without EEG specifics.
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
import torch

from metaalign.encoder import Deltas


def flat_grad(loss: torch.Tensor, deltas: Deltas) -> torch.Tensor:
    names = sorted(deltas)
    grads = torch.autograd.grad(loss, [deltas[n] for n in names], allow_unused=True, retain_graph=False)
    return torch.cat([(g if g is not None else torch.zeros_like(deltas[n])).flatten()
                      for n, g in zip(names, grads)])


def gradient_cosine(proxy: Callable[[Deltas], torch.Tensor], task: Callable[[Deltas], torch.Tensor],
                    deltas: Deltas) -> tuple[float, float, float]:
    """(rho, |grad proxy|, |grad task|) at ``deltas`` (leaf tensors requiring grad)."""
    gp = flat_grad(proxy(deltas), deltas)
    gt = flat_grad(task(deltas), deltas)
    rho = torch.nn.functional.cosine_similarity(gp, gt, dim=0)
    return float(rho), float(gp.norm()), float(gt.norm())


def transfer_slope(proxy_losses: Sequence[float], task_losses: Sequence[float]) -> float:
    d_p = proxy_losses[0] - np.asarray(proxy_losses, dtype=float)
    d_t = task_losses[0] - np.asarray(task_losses, dtype=float)
    denom = float(d_p @ d_p)
    return float(d_p @ d_t) / denom if denom > 0 else float("nan")
