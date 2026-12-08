"""Sensor-agnostic tokens: one token per (sensor, time patch).

A sensor is described only by its 3-D coordinates (and optionally a type id), so
the same weights handle any montage, sensor count or device.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def normalise_coords(coords: torch.Tensor) -> torch.Tensor:
    """Centre a montage and scale it to unit radius (sensors, 3) -> (sensors, 3)."""
    c = coords - coords.mean(dim=-2, keepdim=True)
    return c / c.norm(dim=-1).amax(dim=-1, keepdim=True).clamp_min(1e-8)


class SensorEmbedding(nn.Module):
    """Gaussian Fourier features of normalised coordinates, then an MLP."""

    def __init__(self, d: int, n_freq: int = 32, scale: float = 3.0, n_types: int = 4, seed: int = 0) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.register_buffer("freqs", torch.randn(3, n_freq, generator=g) * scale)
        self.mlp = nn.Sequential(nn.Linear(2 * n_freq, d), nn.GELU(), nn.Linear(d, d))
        self.type_emb = nn.Embedding(n_types, d)

    def forward(self, coords: torch.Tensor, types: torch.Tensor | None = None) -> torch.Tensor:
        proj = 2 * math.pi * normalise_coords(coords) @ self.freqs
        e = self.mlp(torch.cat([proj.sin(), proj.cos()], dim=-1))
        if types is not None:
            e = e + self.type_emb(types)
        return e


class PatchTokenizer(nn.Module):
    """(B, C, T) -> (B, C, P, d) with non-overlapping patches of ``patch`` samples."""

    def __init__(self, patch: int, d: int, max_patches: int = 64) -> None:
        super().__init__()
        self.patch = patch
        self.proj = nn.Linear(patch, d)
        self.time_pos = nn.Parameter(torch.randn(max_patches, d) * 0.02)

    def n_patches(self, samples: int) -> int:
        return samples // self.patch

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t = x.shape
        p = self.n_patches(t)
        patches = x[..., : p * self.patch].reshape(b, c, p, self.patch)
        return self.proj(patches) + self.time_pos[:p]
