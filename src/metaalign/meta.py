"""Episodic meta-learning of adaptation from unlabelled context.

An :class:`Episode` is one instance (subject, session, device, ...) split in
time order into

- ``context``: unlabelled observations available before adaptation,
- ``inner``: a list of inner-loop batches (label-free unless a label budget is
  granted, in which case they may carry ``y``),
- ``query``: later observations with target embeddings, used only for the outer
  loss during meta-training and for evaluation otherwise.

:func:`adapt` turns an episode into deltas: the context module's output (or
zeros) followed by ``K`` differentiable inner steps. :func:`outer_loss` scores
the adapted model on the query set. With ``second_order=True`` the outer
gradient flows through the inner steps (MAML); otherwise first-order.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn

from metaalign.context import ContextEncoder
from metaalign.encoder import Deltas, SourceEncoder, contrastive, target_head
from metaalign.inner import OBJECTIVES, InnerContext


@dataclass
class Episode:
    coords: torch.Tensor                 # (C, 3)
    context_x: torch.Tensor | None       # (N, C, T) unlabelled, or None
    inner: list[dict]                    # batches for the inner objectives
    query_x: torch.Tensor                # (Q, C, T)
    query_y: torch.Tensor                # (Q, D) frozen target embeddings
    instance: str = ""


@dataclass
class MetaConfig:
    inner_objectives: dict[str, float] = field(default_factory=lambda: {"latent_mask": 1.0})
    inner_steps: int = 0
    inner_lr: float = 0.1
    learn_inner_lr: bool = True
    second_order: bool = True
    use_context: bool = True
    tt_kinds: tuple[str, ...] = ("mix_w",)  # deltas for plain TTT when there is no context module


DELTA_NAMES = ("mix_w", "mix_u", "mix_v", "mix_b", "film", "target_film")


class InnerLR(nn.Module):
    """One learnable log step size per delta name (Meta-SGD style, scalar per tensor)."""

    def __init__(self, init: float, learn: bool, names: tuple[str, ...] = DELTA_NAMES) -> None:
        super().__init__()
        self.log_lr = nn.ParameterDict({
            n: nn.Parameter(torch.tensor(float(init)).log(), requires_grad=learn) for n in names
        })

    def forward(self, name: str) -> torch.Tensor:
        return self.log_lr[name].exp()


def inner_loss(model: SourceEncoder, deltas: Deltas | None, batch: dict, cfg: MetaConfig,
               ictx: InnerContext) -> torch.Tensor:
    return sum(w * OBJECTIVES[name](model, deltas, batch, ictx) for name, w in cfg.inner_objectives.items())


def adapt(model: SourceEncoder, ctx_module: ContextEncoder | None, ep: Episode, cfg: MetaConfig,
          lrs: InnerLR, ictx: InnerContext, create_graph: bool) -> Deltas:
    if cfg.use_context and ctx_module is not None and ep.context_x is not None:
        deltas = ctx_module(model, ep.context_x, ep.coords)
    else:
        deltas = model.zero_deltas(ep.coords.size(0), cfg.tt_kinds, device=ep.coords.device)
    if cfg.inner_steps == 0:
        return deltas
    names = list(deltas)
    # create_graph=False is first-order MAML: the inner gradients are constants, but the
    # outer gradient still reaches the starting deltas (context module) and the step sizes.
    for k in range(cfg.inner_steps):
        batch = ep.inner[k % len(ep.inner)]
        loss = inner_loss(model, deltas, batch, cfg, ictx)
        grads = torch.autograd.grad(loss, [deltas[n] for n in names], create_graph=create_graph,
                                    allow_unused=True)
        deltas = {n: deltas[n] - lrs(n) * g if g is not None else deltas[n] for n, g in zip(names, grads)}
    return deltas


def outer_loss(model: SourceEncoder, deltas: Deltas | None, ep: Episode) -> torch.Tensor:
    emb = model(ep.query_x, ep.coords, deltas)
    return contrastive(emb, target_head(ep.query_y, deltas), model.scale)


@torch.no_grad()
def retrieval_topk(model: SourceEncoder, deltas: Deltas | None, x: torch.Tensor, coords: torch.Tensor,
                   gallery: torch.Tensor, k: int = 5, batch: int = 512) -> tuple[float, float]:
    """Top-1/Top-k for query i against gallery i (a closed candidate list)."""
    import torch.nn.functional as F

    embs = torch.cat([model(x[i:i + batch], coords, deltas) for i in range(0, x.size(0), batch)])
    sims = F.normalize(embs, dim=-1) @ F.normalize(target_head(gallery, deltas), dim=-1).t()
    rank = (sims > sims.diag()[:, None]).sum(dim=1)
    return float((rank < 1).float().mean()), float((rank < k).float().mean())
