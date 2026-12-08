"""Context module: an instance's unlabelled data -> adaptation deltas (a hypernetwork).

It reads a set of unlabelled trials from one instance, summarises every sensor
over trials and time, lets sensors exchange information (so cross-sensor
structure such as covariance can be captured), and emits deltas for
:class:`metaalign.encoder.SourceEncoder`. All output layers start at zero, so a
freshly built context module leaves the base model unchanged.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from metaalign.encoder import Attention, Deltas, SourceEncoder, apply_deltas_to_input


class _SetBlock(nn.Module):
    """Pre-norm self-attention + MLP over the sensor set (double-backward safe)."""

    def __init__(self, d: int, heads: int) -> None:
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.att = Attention(d, heads, 0.0)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        h = h + self.att(self.n1(h))
        return h + self.mlp(self.n2(h))


class ContextEncoder(nn.Module):
    def __init__(self, encoder: SourceEncoder, d: int = 128, rank: int = 16, layers: int = 2, heads: int = 4,
                 kinds: tuple[str, ...] = ("mix_lr", "mix_b", "film"), target_dim: int | None = None) -> None:
        super().__init__()
        self.kinds, self.rank, self.depth, self.d_enc = kinds, rank, encoder.depth, encoder.d
        self.inp = nn.Linear(4 * encoder.d, d)
        self.mix = nn.ModuleList([_SetBlock(d, heads) for _ in range(layers)])
        self.u = nn.Linear(d, rank)
        self.v = nn.Linear(d, rank)
        self.b = nn.Linear(d, 1)
        self.film = nn.Linear(d, encoder.depth * 2 * encoder.d)
        self.target_film = nn.Linear(d, 2 * target_dim) if target_dim else None
        for m in (self.u, self.b, self.film) + ((self.target_film,) if self.target_film else ()):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, encoder: SourceEncoder, x_ctx: torch.Tensor, coords: torch.Tensor) -> Deltas:
        """x_ctx (N, C, T) unlabelled trials of one instance -> deltas with batch dim 1."""
        tok = encoder.tokenizer(x_ctx)  # (N, C, P, d): raw patch features, before any adaptation
        mean = tok.mean(dim=(0, 2))
        std = tok.std(dim=(0, 2))
        sensor = encoder.sensor(coords)
        # Per-sensor signal power, a cheap proxy for impedance / noise level.
        power = x_ctx.pow(2).mean(dim=(0, 2), keepdim=False).log1p()[:, None].expand(-1, encoder.d)
        h = self.inp(torch.cat([mean, std, sensor, power], dim=-1))[None]
        for blk in self.mix:
            h = blk(h)
        h = h[0]  # (C, d)
        g = h.mean(dim=0)
        out: Deltas = {}
        if "mix_lr" in self.kinds:
            out["mix_u"] = self.u(h)[None] / self.rank ** 0.5
            out["mix_v"] = self.v(h)[None] / self.rank ** 0.5
        if "mix_b" in self.kinds:
            out["mix_b"] = self.b(h)[None, :, 0]
        if "film" in self.kinds:
            out["film"] = self.film(g).view(1, self.depth, 2, self.d_enc)
        if self.target_film is not None:
            out["target_film"] = self.target_film(g).view(1, 2, -1)
        return out


__all__ = ["ContextEncoder", "apply_deltas_to_input"]
