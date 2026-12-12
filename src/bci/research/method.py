"""Editable method for the autoresearch loop (see benchmark.py for the protocol).

Interface:
- ``train(ctx) -> model``: train on ``ctx.eeg`` for ``ctx.steps`` optimiser steps.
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
    steps: int
    device: torch.device
    seed: int
    extra: dict | None = None  # optional extra users: name -> (n_images, 1, C, T), rows aligned with images


FEAT_DIR = "/workspace/data/bci/things-eeg2-atm/features"
HEADS = ("resnet50_l3",)  # extra target spaces: one contrastive head each, scores summed
CFG = dict(ll_w=1.0, ll_beta=1.0, groups=8, ctx_n=256, rank=8, inst_p=0.0, inst_eps=0.3, inst_gain=0.1, batch=512, lr=3e-4, wd=0.01, warmup=0.05, alpha=0.99, recon=1.0, patch=25, ratio=0.5, clip=1.0)


def train(ctx: TrainContext):
    c, dev = CFG, ctx.device
    torch.manual_seed(ctx.seed)
    gen = torch.Generator().manual_seed(ctx.seed)
    rng = np.random.RandomState(ctx.seed)
    eeg = torch.stack([ctx.eeg[s] for s in ctx.subjects]).to(dev)  # (S, N, R, C, T) f16
    S, N = eeg.shape[:2]
    img = ctx.img_feat[torch.from_numpy(ctx.images)].to(dev)
    txt = ctx.txt_feat[torch.from_numpy(ctx.images // 10)].to(dev)
    model = AdaptATMS(num_channels=eeg.shape[3], seq_len=eeg.shape[4], d_model=eeg.shape[4], layers=4).to(dev)
    model.hyper = HyperAdapter(eeg.shape[3], c["rank"]).to(dev)
    # second target space: low-level image features (colour thumbnail, Gabor energy), strong at 40-160 ms
    tables = [torch.load(f"{FEAT_DIR}/{h}_train.pt").float() for h in HEADS]
    lls = [t[torch.from_numpy(ctx.images)].to(dev) for t in tables]
    model.ll_heads = torch.nn.ModuleList([torch.nn.Linear(1024, t.size(1)) for t in tables]).to(dev)
    from pathlib import Path
    from bci.adapt.data import load_features
    test_clip = load_features(Path("/workspace/data/bci/things-eeg2-atm/compact")).test_img.float()
    model.clip_table = torch.cat([ctx.img_feat.float(), test_clip])  # gallery rows -> image ids (exact CLIP match)
    model.ll_tables = [torch.cat([t, torch.load(f"{FEAT_DIR}/{h}_test.pt").float()]) for t, h in zip(tables, HEADS)]
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["wd"])
    start = time.time()
    model.train()
    for step in range(ctx.steps):
        frac = step / ctx.steps
        lr = c["lr"] * (frac / c["warmup"] if frac < c["warmup"] else 0.5 * (1 + math.cos(math.pi * (frac - c["warmup"]) / (1 - c["warmup"]))))
        for g in opt.param_groups:
            g["lr"] = lr
        rows = torch.from_numpy(rng.randint(0, N, c["batch"])).to(dev)
        G, per = c["groups"], c["batch"] // c["groups"]
        gsub = torch.from_numpy(rng.randint(0, S, G)).to(dev)
        subj = gsub.repeat_interleave(per)
        x = random_rep_average(eeg[subj, rows], gen)
        # one (possibly synthetic) instance per group: subject + instance-level spatial transform
        M = instance_transforms(G, eeg.shape[3], c["inst_p"], c["inst_eps"], c["inst_gain"], dev)
        ctx_rows = torch.from_numpy(rng.randint(0, N, (G, c["ctx_n"]))).to(dev)
        ctx_reps = torch.from_numpy(rng.randint(0, eeg.shape[2], (G, c["ctx_n"]))).to(dev)
        ctx_x = eeg[gsub[:, None], ctx_rows, ctx_reps].float()  # (G, n, C, T)
        ctx_x = torch.einsum("gij,gnjt->gnit", M, ctx_x)
        x = torch.einsum("bij,bjt->bit", M.repeat_interleave(per, 0), x)
        w, b = model.hyper(ctx_x)  # (G, C, C), (G, C)
        x = x + torch.einsum("bij,bjt->bit", w.repeat_interleave(per, 0), x) + b.repeat_interleave(per, 0)[:, :, None]
        emb = model.embed(x)
        loss = c["alpha"] * clip_loss(emb, img[rows], model.logit_scale) + (1 - c["alpha"]) * clip_loss(emb, txt[rows], model.logit_scale)
        for head, ll in zip(model.ll_heads, lls):
            loss = loss + c["ll_w"] * clip_loss(head(emb), ll[rows], model.logit_scale)
        if c["recon"] > 0:
            m = patch_mask(x.size(0), x.size(1), x.size(2), c["patch"], c["ratio"], gen, dev)
            loss = loss + c["recon"] * masked_recon_loss(model, x, m)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), c["clip"])
        opt.step()
    print(f"trained {ctx.steps} steps in {time.time() - start:.0f}s", flush=True)
    model.eval()
    return model


def instance_transforms(G, C, p, eps, gain_sd, dev):
    on = (torch.rand(G, 1, 1, device=dev) < p).float()
    A = torch.randn(G, C, C, device=dev) / math.sqrt(C)
    e = torch.rand(G, 1, 1, device=dev) * eps * on
    g = torch.exp(torch.randn(G, C, 1, device=dev) * gain_sd * on)
    return g * (torch.eye(C, device=dev) + e * A)


class HyperAdapter(torch.nn.Module):
    """Context hypernetwork: the user's unlabelled trials -> spatial adapter (low rank + bias).

    Reads the trace-normalised spatial covariance and channel means of the context and emits
    W = U V^T, b. The output layer is zero-initialised, so it starts as the identity."""

    def __init__(self, C: int, rank: int, hidden: int = 512):
        super().__init__()
        self.C, self.r = C, rank
        self.iu = torch.triu_indices(C, C)
        self.net = torch.nn.Sequential(torch.nn.Linear(self.iu.size(1) + C, hidden), torch.nn.GELU(),
                                       torch.nn.Linear(hidden, hidden), torch.nn.GELU())
        self.out = torch.nn.Linear(hidden, 2 * C * rank + C)
        torch.nn.init.zeros_(self.out.weight); torch.nn.init.zeros_(self.out.bias)
        with torch.no_grad():  # V starts random (U = 0), or neither factor would ever get a gradient
            self.out.bias[C * rank : 2 * C * rank] = torch.randn(C * rank) / math.sqrt(C)

    def forward(self, ctx: torch.Tensor):  # (G, n, C, T)
        x = ctx - ctx.mean(dim=3, keepdim=True)
        cov = torch.einsum("gnct,gndt->gcd", x, x) / (x.size(1) * x.size(3))
        cov = cov / (cov.diagonal(dim1=1, dim2=2).mean(1)[:, None, None] + 1e-8)
        mean = ctx.mean(dim=(1, 3))
        feat = torch.cat([cov[:, self.iu[0], self.iu[1]], mean / (mean.std(1, keepdim=True) + 1e-6)], 1)
        o = self.out(self.net(feat))
        C, r = self.C, self.r
        U = o[:, : C * r].view(-1, C, r)
        V = o[:, C * r : 2 * C * r].view(-1, C, r)
        return U @ V.transpose(1, 2), o[:, 2 * C * r :] * 0.0  # bias disabled: data are baseline-corrected


EVAL = dict(cal_steps=50, cal_lr=0.05, csls_k=50, cal_ref_n=300)  # per-user settings; calibration lr x min(1, sqrt(n / cal_ref_n))


class Predictor:
    """Cosine scores with inductive CSLS: each gallery item's hubness is its mean similarity to its
    k nearest embeddings of the user's unlabelled trials (label-free)."""

    def __init__(self, model, unlabeled, device, w=None, b=None, k=None):
        self.model, self.w, self.b, self.k = model, w, b, k or EVAL["csls_k"]
        with torch.no_grad():
            raw = torch.cat([self.model.embed(apply_adapter(u.to(device), self.w, self.b)) for u in unlabeled.split(1000)])
            self.pool = F.normalize(raw, dim=1)
            self.pool_ll = [F.normalize(h(raw), dim=1) for h in self.model.ll_heads]
            self.C = F.normalize(model.clip_table.to(device), dim=1)
            self.LL = [t.to(device) for t in model.ll_tables]

    def _emb(self, x):
        return F.normalize(self.model.embed(apply_adapter(x, self.w, self.b)), dim=1)

    @torch.no_grad()
    def scores(self, q: torch.Tensor, gallery: torch.Tensor) -> torch.Tensor:
        g = F.normalize(gallery, dim=1)
        hub = (g @ self.pool.t()).topk(self.k, dim=1).values.mean(1)
        raw = self.model.embed(apply_adapter(q, self.w, self.b))
        s = 2 * F.normalize(raw, dim=1) @ g.t() - hub[None, :]
        sim, idx = (g @ self.C.t()).max(1)
        assert sim.min() > 0.999, "gallery image not in the feature table"
        for head, pool, table in zip(self.model.ll_heads, self.pool_ll, self.LL):
            gl = F.normalize(table[idx], dim=1)
            hub_l = (gl @ pool.t()).topk(self.k, dim=1).values.mean(1)
            s = s + CFG["ll_beta"] * (2 * F.normalize(head(raw), dim=1) @ gl.t() - hub_l[None, :])
        return s


def adapt(model, unlabeled: torch.Tensor, calib, device) -> Predictor:
    with torch.no_grad():
        w0, b0 = model.hyper(unlabeled[None].to(device))
    w0, b0 = w0[0], b0[0]
    if calib is None:
        return Predictor(model, unlabeled, device, w0, b0)
    x, f = calib[0].to(device), calib[1].to(device)
    w = w0.clone().requires_grad_(True)
    b = b0.clone().requires_grad_(True)
    for p in model.parameters():
        p.requires_grad_(False)
    lr = EVAL["cal_lr"] * (min(1.0, (x.size(0) / EVAL["cal_ref_n"]) ** 0.5) if EVAL["cal_ref_n"] else 1.0)
    opt = torch.optim.SGD([w, b], lr=lr)  # small calibration sets overfit: shrink the step
    g = torch.Generator().manual_seed(0)
    for _ in range(EVAL["cal_steps"]):
        idx = torch.randperm(x.size(0), generator=g)[:256].to(device)
        loss = clip_loss(model.embed(apply_adapter(x[idx], w, b)), f[idx], model.logit_scale)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    for p in model.parameters():
        p.requires_grad_(True)
    return Predictor(model, unlabeled, device, w.detach(), b.detach())


# SESAME reimplementation replaces the method (bci/research/sesame.py)
from bci.research.sesame import ADAPT_VARIANTS, adapt, dump_embeddings, load_model, save_model, train  # noqa: E402,F401,F811
