"""Editable method for the autoresearch loop (see benchmark.py for the protocol).

Interface:
- ``train(ctx) -> model``: train on ``ctx.eeg`` within ``ctx.minutes`` of wall clock.
- ``adapt(model, unlabeled, calib, device) -> Predictor``: per new user. ``unlabeled`` is
  (N, C, T) single trials without stimulus ids; ``calib`` is None (zero-label) or
  ``(x (300, C, T), img_feat (300, D))``. ``Predictor.scores(q, gallery) -> (Q, G)``.

Baseline: D1 stage-A recipe (subject-agnostic ATM-S, clip + masked reconstruction,
random repetition averaging), final weights; calibration fine-tunes the 63x63 input
adapter on the 300 labelled trials.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from bci.adapt.data import random_rep_average
from bci.adapt.model import AdaptATMS, apply_adapter, clip_loss, masked_recon_loss, patch_mask


@dataclass
class TrainContext:
    subjects: list
    eeg: dict  # subject -> (n_images, reps, C, T) float16, rows aligned with ``images``
    images: np.ndarray  # global image ids
    img_feat: torch.Tensor  # (16540, D)
    txt_feat: torch.Tensor  # (1654, D)
    minutes: float
    device: torch.device
    seed: int


CFG = dict(batch=512, lr=3e-4, wd=0.01, warmup=0.05, alpha=0.99, recon=1.0, patch=25, ratio=0.5, clip=1.0)


def train(ctx: TrainContext):
    c, dev = CFG, ctx.device
    torch.manual_seed(ctx.seed)
    gen = torch.Generator().manual_seed(ctx.seed)
    rng = np.random.RandomState(ctx.seed)
    eeg = torch.stack([ctx.eeg[s] for s in ctx.subjects]).to(dev)  # (S, N, R, C, T) f16
    S, N = eeg.shape[:2]
    img = ctx.img_feat[torch.from_numpy(ctx.images)].to(dev)
    txt = ctx.txt_feat[torch.from_numpy(ctx.images // 10)].to(dev)
    model = AdaptATMS(num_channels=eeg.shape[3], seq_len=eeg.shape[4], d_model=eeg.shape[4]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["wd"])
    budget, start, step = ctx.minutes * 60, time.time(), 0
    model.train()
    while (frac := (time.time() - start) / budget) < 1:
        lr = c["lr"] * (frac / c["warmup"] if frac < c["warmup"] else 0.5 * (1 + math.cos(math.pi * (frac - c["warmup"]) / (1 - c["warmup"]))))
        for g in opt.param_groups:
            g["lr"] = lr
        rows = torch.from_numpy(rng.randint(0, N, c["batch"])).to(dev)
        subj = torch.from_numpy(rng.randint(0, S, c["batch"])).to(dev)
        x = random_rep_average(eeg[subj, rows], gen)
        emb = model.embed(x)
        loss = c["alpha"] * clip_loss(emb, img[rows], model.logit_scale) + (1 - c["alpha"]) * clip_loss(emb, txt[rows], model.logit_scale)
        if c["recon"] > 0:
            m = patch_mask(x.size(0), x.size(1), x.size(2), c["patch"], c["ratio"], gen, dev)
            loss = loss + c["recon"] * masked_recon_loss(model, x, m)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), c["clip"])
        opt.step()
        step += 1
    print(f"trained {step} steps in {time.time() - start:.0f}s", flush=True)
    model.eval()
    return model


class Predictor:
    def __init__(self, model, w=None, b=None):
        self.model, self.w, self.b = model, w, b

    @torch.no_grad()
    def scores(self, q: torch.Tensor, gallery: torch.Tensor) -> torch.Tensor:
        e = F.normalize(self.model.embed(apply_adapter(q, self.w, self.b)), dim=1)
        return e @ F.normalize(gallery, dim=1).t()


def adapt(model, unlabeled: torch.Tensor, calib, device) -> Predictor:
    if calib is None:
        return Predictor(model)
    x, f = calib[0].to(device), calib[1].to(device)
    C = x.size(1)
    w = torch.zeros(C, C, device=device, requires_grad=True)
    b = torch.zeros(C, device=device, requires_grad=True)
    for p in model.parameters():
        p.requires_grad_(False)
    opt = torch.optim.SGD([w, b], lr=0.1)
    g = torch.Generator().manual_seed(0)
    for _ in range(50):
        idx = torch.randperm(x.size(0), generator=g)[:256].to(device)
        loss = clip_loss(model.embed(apply_adapter(x[idx], w, b)), f[idx], model.logit_scale)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    for p in model.parameters():
        p.requires_grad_(True)
    return Predictor(model, w.detach(), b.detach())
