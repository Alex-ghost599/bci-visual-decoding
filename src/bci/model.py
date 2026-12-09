"""ATM-S encoder used by the retrieval baseline.

The architecture follows the reference implementation in
ncclab-sustech/EEG_Image_decode (MIT, commit 49cb3a2). It is kept here as a
small, readable module so the training protocol can be audited without the
upstream image-loading and experiment code.

Input:  EEG tensor (batch, 63 channels, 250 time samples)
Output: embedding tensor (batch, 1024) aligned with CLIP ViT-H-14 features.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEmbedding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = (
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * -(math.log(10000.0) / d_model)
        ).exp()
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pe[:, : x.size(1)]


class SubjectEmbedding(nn.Module):
    def __init__(self, num_subjects: int, d_model: int) -> None:
        super().__init__()
        self.subject_embedding = nn.Embedding(num_subjects, d_model)
        self.shared_embedding = nn.Parameter(torch.randn(1, d_model))

    def forward(self, subject_ids: torch.Tensor) -> torch.Tensor:
        valid = (subject_ids >= 0) & (subject_ids < self.subject_embedding.num_embeddings)
        if not bool(valid.all()):
            return self.shared_embedding.expand(subject_ids.size(0), 1, -1)
        return self.subject_embedding(subject_ids).unsqueeze(1)


class DataEmbedding(nn.Module):
    """Embed channels as tokens and prepend one subject token."""

    def __init__(self, d_model: int, seq_len: int, num_subjects: int, dropout: float) -> None:
        super().__init__()
        self.value_embedding = nn.Linear(seq_len, d_model)
        self.position_embedding = PositionalEmbedding(d_model)
        self.subject_embedding = SubjectEmbedding(num_subjects, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, subject_ids: torch.Tensor) -> torch.Tensor:
        # x: (B, channels, time) -> (B, channels, d_model)
        x = self.value_embedding(x)
        x = x + self.position_embedding(x)
        subject_emb = self.subject_embedding(subject_ids)
        x = torch.cat([subject_emb, x], dim=1)
        return self.dropout(x)


class FullAttention(nn.Module):
    def __init__(self, attention_dropout: float) -> None:
        super().__init__()
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, queries: torch.Tensor, keys: torch.Tensor, values: torch.Tensor):
        _, _, _, d_keys = queries.shape
        scale = 1.0 / math.sqrt(d_keys)
        scores = torch.einsum("blhe,bshe->bhls", queries, keys)
        attention = self.dropout(torch.softmax(scale * scores, dim=-1))
        out = torch.einsum("bhls,bshd->blhd", attention, values)
        return out.contiguous(), attention


class AttentionLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        d_keys = d_model // n_heads
        self.inner_attention = FullAttention(dropout)
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_keys * n_heads)
        self.out_projection = nn.Linear(d_keys * n_heads, d_model)
        self.n_heads = n_heads

    def forward(self, queries: torch.Tensor, keys: torch.Tensor, values: torch.Tensor):
        batch, length, _ = queries.shape
        source_length = keys.shape[1]
        heads = self.n_heads
        queries = self.query_projection(queries).view(batch, length, heads, -1)
        keys = self.key_projection(keys).view(batch, source_length, heads, -1)
        values = self.value_projection(values).view(batch, source_length, heads, -1)
        out, attention = self.inner_attention(queries, keys, values)
        out = out.view(batch, length, -1)
        return self.out_projection(out), attention


class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.attention = AttentionLayer(d_model, n_heads, dropout)
        self.conv1 = nn.Conv1d(d_model, d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(d_ff, d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        new_x, _ = self.attention(x, x, x)
        x = x + self.dropout(new_x)
        y = self.norm1(x)
        y = self.dropout(F.gelu(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        return self.norm2(x + y)


class Encoder(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float, layers: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(layers)]
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


class PatchEmbedding(nn.Module):
    def __init__(self, emb_size: int = 40, num_channels: int = 63) -> None:
        super().__init__()
        self.tsconv = nn.Sequential(
            nn.Conv2d(1, 40, (1, 25), stride=(1, 1)),
            nn.AvgPool2d((1, 51), (1, 5)),
            nn.BatchNorm2d(40),
            nn.ELU(),
            nn.Conv2d(40, 40, (num_channels, 1), stride=(1, 1)),
            nn.BatchNorm2d(40),
            nn.ELU(),
            nn.Dropout(0.5),
        )
        self.projection = nn.Conv2d(40, emb_size, (1, 1), stride=(1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 63, 250)
        x = x.unsqueeze(1)
        x = self.tsconv(x)
        x = self.projection(x)
        # (B, emb, 1, tokens) -> (B, tokens, emb)
        return x.permute(0, 2, 3, 1).reshape(x.size(0), -1, x.size(1))


class EncEeg(nn.Module):
    def __init__(self, emb_size: int = 40, num_channels: int = 63) -> None:
        super().__init__()
        self.patch = PatchEmbedding(emb_size, num_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch(x)
        return x.reshape(x.size(0), -1)


class ProjEeg(nn.Module):
    def __init__(self, embedding_dim: int = 1440, proj_dim: int = 1024, dropout: float = 0.5) -> None:
        super().__init__()
        self.linear = nn.Linear(embedding_dim, proj_dim)
        self.residual = nn.Sequential(
            nn.GELU(),
            nn.Linear(proj_dim, proj_dim),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(proj_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear(x)
        return self.norm(x + self.residual(x))


class ATMS(nn.Module):
    """Adaptive Temporal-spatial encoder used by ATM-S."""

    def __init__(
        self,
        num_subjects: int = 10,
        num_channels: int = 63,
        seq_len: int = 250,
        d_model: int = 250,
        n_heads: int = 4,
        d_ff: int = 256,
        dropout: float = 0.25,
        layers: int = 1,
        strip_subject_token: bool = False,
        subject_adapter: bool = False,
        image_dim: int = 1024,
    ) -> None:
        super().__init__()
        self.num_channels = num_channels
        self.strip_subject_token = bool(strip_subject_token)
        self.subject_adapter = bool(subject_adapter)
        self.subject_proj = None
        if self.subject_adapter:
            self.subject_proj = nn.ModuleList(
                [nn.Linear(num_channels, num_channels) for _ in range(num_subjects)]
            )
            for layer in self.subject_proj:
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)
        self.embedding = DataEmbedding(d_model, seq_len, num_subjects, dropout)
        self.encoder = Encoder(d_model, n_heads, d_ff, dropout, layers)
        self.enc_eeg = EncEeg(num_channels=num_channels)
        self.proj_eeg = ProjEeg()
        self.image_dim = int(image_dim)
        self.image_head = None
        if self.image_dim != 1024:
            self.image_head = nn.Linear(1024, self.image_dim)
        self.logit_scale = nn.Parameter(torch.ones([]) * math.log(1 / 0.07))

    def forward(self, x: torch.Tensor, subject_ids: torch.Tensor) -> torch.Tensor:
        if self.subject_proj is not None:
            adapted = x.clone()
            for subject_id in subject_ids.unique().tolist():
                mask = subject_ids == subject_id
                layer = self.subject_proj[int(subject_id)]
                adapted[mask] = x[mask] + layer(x[mask].transpose(1, 2)).transpose(1, 2)
            x = adapted
        x = self.embedding(x, subject_ids)
        x = self.encoder(x)
        if self.strip_subject_token:
            x = x[:, 1 : 1 + self.num_channels, :]
        else:
            x = x[:, : self.num_channels, :]
        x = self.proj_eeg(self.enc_eeg(x))
        if self.image_head is not None:
            x = self.image_head(x)
        return x


class ClipLoss(nn.Module):
    """Symmetric contrastive loss with optional multi-positive image pairs."""

    def forward(
        self,
        eeg_features: torch.Tensor,
        target_features: torch.Tensor,
        logit_scale: torch.Tensor,
        image_ids: torch.Tensor | None = None,
        normalize: bool = False,
    ) -> torch.Tensor:
        if normalize:
            eeg_features = F.normalize(eeg_features, dim=1)
            target_features = F.normalize(target_features, dim=1)
        logits = logit_scale * eeg_features @ target_features.t()
        if image_ids is None:
            labels = torch.arange(logits.size(0), device=logits.device)
            return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels)) / 2.0

        positive = image_ids[:, None].eq(image_ids[None, :])
        log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
        loss_eeg = -(log_prob.masked_fill(~positive, float("-inf")).logsumexp(dim=1)).mean()
        log_prob_t = logits.t() - torch.logsumexp(logits.t(), dim=1, keepdim=True)
        loss_img = -(log_prob_t.masked_fill(~positive, float("-inf")).logsumexp(dim=1)).mean()
        return (loss_eeg + loss_img) / 2.0

class EEGProject(nn.Module):
    """Lightweight residual projector for low-SNR EEG retrieval."""

    def __init__(
        self,
        num_channels: int = 63,
        seq_len: int = 250,
        proj_dim: int = 1024,
        variant: str = "linear",
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        if variant not in {"linear", "conv"}:
            raise ValueError(f"Unknown EEGProject variant: {variant}")
        self.variant = variant
        if variant == "linear":
            self.temporal = nn.Sequential(
                nn.Conv1d(num_channels, 64, kernel_size=5, padding=2),
                nn.ELU(),
                nn.AdaptiveAvgPool1d(32),
            )
            feature_dim = 64 * 32
        else:
            self.temporal = nn.Sequential(
                nn.Conv2d(1, 32, (1, 25), stride=(1, 1)),
                nn.AvgPool2d((1, 51), (1, 5)),
                nn.BatchNorm2d(32),
                nn.ELU(),
                nn.Conv2d(32, 32, (num_channels, 1), stride=(1, 1)),
                nn.BatchNorm2d(32),
                nn.ELU(),
                nn.Dropout(dropout),
                nn.AdaptiveAvgPool2d((1, 16)),
            )
            feature_dim = 32 * 16
        self.input_proj = nn.Linear(feature_dim, proj_dim)
        self.residual = nn.Sequential(
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(proj_dim, proj_dim),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(proj_dim)
        self.logit_scale = nn.Parameter(torch.ones([]) * math.log(1 / 0.07))

    def forward(self, x: torch.Tensor, subject_ids: torch.Tensor | None = None) -> torch.Tensor:
        if self.variant == "linear":
            x = self.temporal(x)
        else:
            x = self.temporal(x.unsqueeze(1))
        x = x.reshape(x.size(0), -1)
        x = self.input_proj(x)
        return self.norm(x + self.residual(x))

class ImageProjector(nn.Module):
    """Residual shared semantic projection for frozen image features."""

    def __init__(self, dim: int = 1024, hidden: int = 1024, dropout: float = 0.3) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return F.normalize(features + self.mlp(features), dim=1)



# Backwards-compatible name for the residual image projection head.
SharedSemanticProjector = ImageProjector
