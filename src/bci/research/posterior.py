"""Closed-form per-user posterior in embedding space, with hyperparameters from an amortising hypernetwork.

Shared by scripts/posterior_adapt.py (offline study on dumped embeddings) and methods that apply it at adaptation time.
Embeddings are L2-normalised per head: (n, H, D). See scripts/posterior_adapt.py for the posterior family.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

KINDS = ("k1", "k2", "k4")
LOGK = {"k1": 0.0, "k2": np.log(2), "k4": np.log(4)}
REF_LAMS = (1.0, 30.0, 1e3)  # hypernetwork features: leave-one-out accuracy at these strengths


def ridge(Z, T, lam):
    """Z, T (H, m, D); lam (H,) -> s (H,), B (H, D, D), hat diagonal (H, m), fitted residual target R, fit RB."""
    s = (T * Z).sum((1, 2)) / (Z * Z).sum((1, 2))
    R = T - s[:, None, None] * Z
    D = Z.size(2)
    G = Z.transpose(1, 2) @ Z + lam[:, None, None] * torch.eye(D, device=Z.device)
    B = torch.linalg.solve(G, Z.transpose(1, 2) @ R)
    return s, B, R


def loo_pred(Z, T, lam):
    """Leave-one-out predictions y_i (H, m, D) of the ridge map, closed form."""
    s, B, R = ridge(Z, T, lam)
    D = Z.size(2)
    G = Z.transpose(1, 2) @ Z + lam[:, None, None] * torch.eye(D, device=Z.device)
    Hd = (Z * torch.linalg.solve(G, Z.transpose(1, 2)).transpose(1, 2)).sum(2)  # (H, m) hat diagonal
    res = (R - Z @ B) / (1 - Hd)[:, :, None]
    return s[:, None, None] * Z + (R - res)


def loo_acc_per_head(Z, T, lam):
    y = F.normalize(loo_pred(Z, T, lam), dim=2)
    S = y @ T.transpose(1, 2)  # (H, m, m)
    tgt = S.diagonal(dim1=1, dim2=2)[:, :, None]
    return ((S >= tgt).sum(2) == 1).float().mean(1)  # (H,)


class State:
    def __init__(self, U, E_unl, E_lab, T_lab, a, lam, w):
        """U: dict with "tmean" (H, D) (other keys unused)."""
        self.u = a * (E_unl.mean(0) - U["tmean"])  # (H, D)
        self.w = w
        self.s = self.B = None
        if E_lab is not None:
            Z = F.normalize(E_lab - self.u, dim=2).transpose(0, 1)
            self.s, self.B, _ = ridge(Z, T_lab.transpose(0, 1), lam)

    def embed(self, Q):  # (q, H, D) -> (q, H, D)
        z = F.normalize(Q - self.u, dim=2)
        if self.B is not None:
            z = F.normalize(self.s[None, :, None] * z + torch.einsum("qhd,hde->qhe", z, self.B), dim=2)
        return z

    def scores(self, Q, Tg):
        return torch.einsum("h,qhd,ghd->qg", self.w, self.embed(Q), Tg)


def features(U, E_unl, E_lab, T_lab, n, m, kind):
    H = E_unl.size(1)
    u = E_unl.mean(0) - U["tmean"]
    f = [np.log(n) / 8, np.log(m + 1) / 7, LOGK[kind]]
    f += u.norm(dim=1).tolist() + E_unl.mean(0).norm(dim=1).tolist()
    for lam in REF_LAMS:
        if m:
            Z = F.normalize(E_lab - u, dim=2).transpose(0, 1)
            f += loo_acc_per_head(Z, T_lab.transpose(0, 1), torch.full((H,), lam)).tolist()
        else:
            f += [0.0] * H
    return torch.tensor(f, dtype=torch.float32)


class Hyper(torch.nn.Module):
    """Invariant statistics of the supplied data -> posterior hyperparameters (a, lam_h, w_h). Zero-initialised output:
    it starts at a = 1, lam = 30, equal weights."""

    def __init__(self, n_in, H, hidden=64):
        super().__init__()
        self.H = H
        self.net = torch.nn.Sequential(torch.nn.Linear(n_in, hidden), torch.nn.GELU(), torch.nn.Linear(hidden, hidden),
                                       torch.nn.GELU(), torch.nn.Linear(hidden, 1 + 2 * H))
        torch.nn.init.zeros_(self.net[-1].weight); torch.nn.init.zeros_(self.net[-1].bias)

    def forward(self, f):
        o = self.net(f)
        H = self.H
        return 1 + 0.5 * torch.tanh(o[0]), torch.exp(np.log(30.0) + 3 * torch.tanh(o[1 : 1 + H] / 3)), \
            H * torch.softmax(o[1 + H :], 0)
