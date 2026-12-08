"""Compact LaBraM-Base encoder that loads the braindecode ``labram-pretrained`` weights.

LaBraM (Jiang et al., ICLR 2024) is pretrained by masked code prediction on ~2,500 h of
EEG. This re-implementation follows braindecode 1.2's ``Labram`` (BSD-3-Clause,
Wei-Bang Jiang and Bruno Aristimunha) in neural-tokenizer mode, with the parameter names
of its state dict, but without braindecode's dependencies. Input: (B, C, n_patches*200)
at 200 Hz in units of 100 uV; channels are looked up by name in the pretraining list.

Weights: https://huggingface.co/braindecode/labram-pretrained (model.safetensors, config.json).
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class _TemporalConv(nn.Module):
    def __init__(self, out: int = 8):
        super().__init__()
        self.conv1 = nn.Conv2d(1, out, (1, 15), stride=(1, 8), padding=(0, 7))
        self.norm1 = nn.GroupNorm(4, out)
        self.conv2 = nn.Conv2d(out, out, (1, 3), padding=(0, 1))
        self.norm2 = nn.GroupNorm(4, out)
        self.conv3 = nn.Conv2d(out, out, (1, 3), padding=(0, 1))
        self.norm3 = nn.GroupNorm(4, out)

    def forward(self, x):  # (B, C, P, 200) -> (B, C*P, 200)
        B, C, P, S = x.shape
        x = x.reshape(B, 1, C * P, S)
        x = F.gelu(self.norm1(self.conv1(x)))
        x = F.gelu(self.norm2(self.conv2(x)))
        x = F.gelu(self.norm3(self.conv3(x)))  # (B, 8, C*P, 25)
        return x.permute(0, 2, 3, 1).reshape(B, C * P, -1)  # "(T C)" flattening


class _Attention(nn.Module):
    def __init__(self, dim: int, heads: int, attn_drop: float = 0.0):
        super().__init__()
        self.heads, hd = heads, dim // heads
        self.scale = hd ** -0.5
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.q_norm, self.k_norm = nn.LayerNorm(hd, eps=1e-6), nn.LayerNorm(hd, eps=1e-6)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = attn_drop

    def forward(self, x):
        B, N, D = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        q, k = self.q_norm(q).type_as(v), self.k_norm(k).type_as(v)
        o = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop if self.training else 0.0,
                                           scale=self.scale)
        return self.proj(o.transpose(1, 2).reshape(B, N, D))


class _Block(nn.Module):
    def __init__(self, dim: int, heads: int, drop_path: float = 0.0):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim, eps=1e-6), nn.LayerNorm(dim, eps=1e-6)
        self.attn = _Attention(dim, heads)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
        self.gamma_1 = nn.Parameter(torch.full((dim,), 0.1))
        self.gamma_2 = nn.Parameter(torch.full((dim,), 0.1))
        self.drop_path = drop_path

    def _dp(self, y):
        if not self.training or self.drop_path == 0:
            return y
        keep = (torch.rand(y.size(0), 1, 1, device=y.device) > self.drop_path).to(y.dtype)
        return y * keep / (1 - self.drop_path)

    def forward(self, x):
        x = x + self._dp(self.gamma_1 * self.attn(self.norm1(x)))
        return x + self._dp(self.gamma_2 * self.mlp(self.norm2(x)))


class LaBraM(nn.Module):
    """LaBraM-Base. ``forward(x)`` -> (B, 1 + C*P, 200) token states (index 0 = [CLS])."""

    PATCH = 200

    def __init__(self, ch_names: list[str], pretrain_ch_names: list[str], depth: int = 12, dim: int = 200,
                 heads: int = 10, max_patches: int = 15, drop_path: float = 0.1):
        super().__init__()
        lut = {n.upper(): i for i, n in enumerate(pretrain_ch_names)}
        missing = [c for c in ch_names if c.upper() not in lut]
        if missing:
            raise ValueError(f"channels unknown to LaBraM: {missing}")
        self.register_buffer("chan_idx", torch.tensor([lut[c.upper()] + 1 for c in ch_names]), persistent=False)
        self.patch_embed = nn.Module()
        self.patch_embed.temporal_conv = _TemporalConv()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.position_embedding = nn.Parameter(torch.zeros(1, len(pretrain_ch_names) + 1, dim))
        self.temporal_embedding = nn.Parameter(torch.zeros(1, max_patches + 1, dim))
        dpr = torch.linspace(0, drop_path, depth).tolist()
        self.blocks = nn.ModuleList([_Block(dim, heads, dpr[i]) for i in range(depth)])
        self.norm = nn.LayerNorm(dim, eps=1e-6)

    @classmethod
    def from_pretrained(cls, root: str | Path, ch_names: list[str], **kw) -> "LaBraM":
        from safetensors.torch import load_file
        root = Path(root)
        cfg = json.loads((root / "config.json").read_text())
        model = cls(ch_names, [c["ch_name"] for c in cfg["chs_info"]], **kw)
        missing, unexpected = model.load_state_dict(load_file(root / "model.safetensors"), strict=False)
        if missing or unexpected:
            raise RuntimeError(f"LaBraM weights mismatch: missing={missing} unexpected={unexpected}")
        return model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, T = x.shape
        P = T // self.PATCH
        h = self.patch_embed.temporal_conv(x[..., : P * self.PATCH].reshape(B, C, P, self.PATCH))
        pos = self.position_embedding[0, self.chan_idx]  # (C, D)
        h = h + pos.repeat_interleave(P, 0)[None] + self.temporal_embedding[0, :P].repeat(C, 1)[None]  # original LaBraM: time_embed[:, 0:P]
        h = torch.cat([self.cls_token.expand(B, -1, -1) + self.position_embedding[:, :1], h], dim=1)
        for blk in self.blocks:
            h = blk(h)
        return self.norm(h)
