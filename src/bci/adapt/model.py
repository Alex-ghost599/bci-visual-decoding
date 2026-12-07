"""ATM-S trunk with a retrieval head, a masked-reconstruction head and a spatial adapter.

The trunk is the T2e2 encoder (subject token stripped, all 63 channel tokens
kept). Every subject uses the shared subject embedding, so the model is
subject-agnostic and a held-out subject is handled the same way as training
subjects. Subject-specific capacity lives only in the spatial adapter
``x -> x + W x + b`` (63 x 63 + 63 parameters), which starts at zero and is the
parameter set updated at test time.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from bci.model import ATMS


class AdaptATMS(nn.Module):
    def __init__(self, num_channels: int = 63, seq_len: int = 250, d_model: int = 250, n_heads: int = 4,
                 d_ff: int = 256, dropout: float = 0.25, layers: int = 1) -> None:
        super().__init__()
        if d_model != seq_len:
            raise ValueError("the reconstruction head assumes d_model == seq_len")
        self.atms = ATMS(num_subjects=1, num_channels=num_channels, seq_len=seq_len, d_model=d_model,
                         n_heads=n_heads, d_ff=d_ff, dropout=dropout, layers=layers,
                         strip_subject_token=True, subject_adapter=False)
        self.recon_head = nn.Linear(d_model, seq_len)
        self.num_channels = num_channels

    @property
    def logit_scale(self) -> torch.Tensor:
        return self.atms.logit_scale.exp().clamp(max=100.0)

    def tokens(self, x: torch.Tensor) -> torch.Tensor:
        ids = torch.full((x.size(0),), -1, dtype=torch.long, device=x.device)  # shared embedding
        h = self.atms.encoder(self.atms.embedding(x, ids))
        return h[:, 1 : 1 + self.num_channels, :]

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return self.atms.proj_eeg(self.atms.enc_eeg(self.tokens(x)))

    def reconstruct(self, x_masked: torch.Tensor) -> torch.Tensor:
        return self.recon_head(self.tokens(x_masked))


def apply_adapter(x: torch.Tensor, weight: torch.Tensor | None, bias: torch.Tensor | None) -> torch.Tensor:
    if weight is None:
        return x
    return x + torch.einsum("ij,bjt->bit", weight, x) + bias[None, :, None]


def patch_mask(batch: int, channels: int, samples: int, patch: int, ratio: float,
               generator: torch.Generator, device: torch.device) -> torch.Tensor:
    """Boolean mask (B, C, T): True where a time patch of a channel is hidden."""
    n_patches = samples // patch
    hidden = torch.rand(batch, channels, n_patches, generator=generator) < ratio
    mask = hidden.repeat_interleave(patch, dim=2)
    if mask.size(2) < samples:
        mask = F.pad(mask, (0, samples - mask.size(2)), value=False)
    return mask.to(device)


def masked_recon_loss(model: AdaptATMS, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    pred = model.reconstruct(x.masked_fill(mask, 0.0))
    return F.mse_loss(pred[mask], x[mask])


def clip_loss(emb: torch.Tensor, targets: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    emb = F.normalize(emb, dim=1)
    targets = F.normalize(targets, dim=1)
    logits = scale * emb @ targets.t()
    labels = torch.arange(logits.size(0), device=logits.device)
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels)) / 2.0


@torch.no_grad()
def top_k(emb: torch.Tensor, gallery: torch.Tensor, k: int = 5) -> tuple[float, float]:
    """Top-1/Top-k for query i matching gallery i."""
    sims = F.normalize(emb, dim=1) @ F.normalize(gallery, dim=1).t()
    rank = (sims > sims.diag()[:, None]).sum(dim=1)
    return float((rank < 1).float().mean()), float((rank < k).float().mean())
