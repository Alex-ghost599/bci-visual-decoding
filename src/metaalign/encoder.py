"""Source-modality encoder with explicit, zero-initialised adaptation deltas.

Adaptation never edits module weights. Every instance-specific change is a
*delta* passed into ``forward``, so the same code serves:

- no adaptation (``deltas=None``),
- test-time training (deltas are leaf tensors updated by an inner loop),
- amortised / in-context adaptation (deltas produced by a context module),
- both (context-produced initialisation plus inner steps, PrimeTTT-style).

Supported deltas (all optional; a leading batch dim of 1 broadcasts):

``mix_w`` (1, C, C)            dense sensor mixing, x <- x + W x (the D1 adapter)
``mix_u``, ``mix_v`` (1, C, r) low-rank sensor mixing, x <- x + U V^T x
``mix_b`` (1, C)               per-sensor offset
``film`` (1, depth, 2, d)      per-block FiLM on token features: h * (1 + g) + b
``target_film`` (1, 2, D)      FiLM on the target head (image-side ablation)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from metaalign.tokens import PatchTokenizer, SensorEmbedding

Deltas = dict[str, torch.Tensor]


def apply_deltas_to_input(x: torch.Tensor, deltas: Deltas | None) -> torch.Tensor:
    if not deltas:
        return x
    out = x
    if "mix_w" in deltas:
        out = out + torch.einsum("bij,bjt->bit", deltas["mix_w"].expand(x.size(0), -1, -1), x)
    if "mix_u" in deltas:
        u = deltas["mix_u"].expand(x.size(0), -1, -1)
        v = deltas["mix_v"].expand(x.size(0), -1, -1)
        out = out + torch.einsum("bir,bjr,bjt->bit", u, v, x)
    if "mix_b" in deltas:
        out = out + deltas["mix_b"][..., None]
    return out


class Attention(nn.Module):
    """Multi-head self-attention written out explicitly, so that it supports the double
    backward pass second-order meta-learning needs (fused SDPA kernels do not)."""

    def __init__(self, d: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        q, k, v = self.qkv(x).view(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        att = self.drop((q @ k.transpose(-2, -1) * (d // self.heads) ** -0.5).softmax(dim=-1))
        return self.out((att @ v).transpose(1, 2).reshape(b, n, d))


class AxialBlock(nn.Module):
    """Attention across sensors (per time patch), then across time (per sensor), then MLP."""

    def __init__(self, d: int, heads: int, mlp_ratio: float = 2.0, dropout: float = 0.1) -> None:
        super().__init__()
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.space = Attention(d, heads, dropout)
        self.time = Attention(d, heads, dropout)
        hidden = int(d * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, d))

    def forward(self, h: torch.Tensor, film: torch.Tensor | None = None) -> torch.Tensor:
        b, c, p, d = h.shape
        s = self.n1(h).permute(0, 2, 1, 3).reshape(b * p, c, d)
        h = h + self.space(s).reshape(b, p, c, d).permute(0, 2, 1, 3)
        t = self.n2(h).reshape(b * c, p, d)
        h = h + self.time(t).reshape(b, c, p, d)
        z = self.n3(h)
        if film is not None:  # (B or 1, 2, d)
            z = z * (1 + film[:, 0, None, None, :]) + film[:, 1, None, None, :]
        return h + self.mlp(z)


class SourceEncoder(nn.Module):
    def __init__(self, out_dim: int, d: int = 128, depth: int = 4, heads: int = 4, patch: int = 25,
                 dropout: float = 0.1, max_patches: int = 64) -> None:
        super().__init__()
        self.d, self.depth, self.out_dim = d, depth, out_dim
        self.tokenizer = PatchTokenizer(patch, d, max_patches)
        self.sensor = SensorEmbedding(d)
        self.mask_token = nn.Parameter(torch.zeros(d))
        self.blocks = nn.ModuleList([AxialBlock(d, heads, dropout=dropout) for _ in range(depth)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * d, out_dim))
        self.predictor = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))  # latent prediction
        self.recon = nn.Linear(d, patch)  # raw-signal reconstruction (negative control)
        self.logit_scale = nn.Parameter(torch.tensor(2.6593))  # log(1/0.07)

    @property
    def scale(self) -> torch.Tensor:
        return self.logit_scale.exp().clamp(max=100.0)

    def tokens(self, x: torch.Tensor, coords: torch.Tensor, deltas: Deltas | None = None,
               mask: torch.Tensor | None = None) -> torch.Tensor:
        """(B, C, T) -> token latents (B, C, P, d). ``mask`` (B, C, P) hides tokens."""
        x = apply_deltas_to_input(x, deltas)
        h = self.tokenizer(x) + self.sensor(coords)[None, :, None, :]
        if mask is not None:
            h = torch.where(mask[..., None], self.mask_token.to(h.dtype), h)
        film = deltas.get("film") if deltas else None
        for i, blk in enumerate(self.blocks):
            h = blk(h, None if film is None else film[:, i])
        return self.norm(h)

    def pool(self, h: torch.Tensor) -> torch.Tensor:
        return self.head(h.mean(dim=(1, 2)))

    def forward(self, x: torch.Tensor, coords: torch.Tensor, deltas: Deltas | None = None) -> torch.Tensor:
        return self.pool(self.tokens(x, coords, deltas))

    def zero_deltas(self, n_sensors: int, kinds: tuple[str, ...] = ("mix_w",), rank: int = 16,
                    device=None) -> Deltas:
        """Leaf delta tensors at the identity (for plain test-time training)."""
        out: Deltas = {}
        if "mix_w" in kinds:
            out["mix_w"] = torch.zeros(1, n_sensors, n_sensors, device=device)
        if "mix_lr" in kinds:  # LoRA-style: U = 0, V fixed random
            out["mix_u"] = torch.zeros(1, n_sensors, rank, device=device)
            out["mix_v"] = torch.randn(1, n_sensors, rank, device=device) / rank ** 0.5
        if "mix_b" in kinds:
            out["mix_b"] = torch.zeros(1, n_sensors, device=device)
        if "film" in kinds:
            out["film"] = torch.zeros(1, self.depth, 2, self.d, device=device)
        for v in out.values():
            v.requires_grad_(True)
        return out


def target_head(targets: torch.Tensor, deltas: Deltas | None) -> torch.Tensor:
    """Frozen target embeddings, optionally modulated by an image-side delta."""
    if deltas and "target_film" in deltas:
        f = deltas["target_film"]
        targets = targets * (1 + f[:, 0]) + f[:, 1]
    return targets


def contrastive(emb: torch.Tensor, targets: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    emb, targets = F.normalize(emb, dim=-1), F.normalize(targets, dim=-1)
    logits = scale * emb @ targets.t()
    labels = torch.arange(logits.size(0), device=logits.device)
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels)) / 2
