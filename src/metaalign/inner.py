"""Inner (adaptation) objectives. All are label-free except ``paired_contrastive``.

Each objective has the signature ``f(model, deltas, batch, ctx) -> scalar loss``
where ``batch`` is a dict of tensors for one instance and ``ctx`` carries the
shared state (EMA teacher, mask ratio, random generator).

``latent_mask``         predict the latents of hidden (sensor, time) tokens, as given
                        by an EMA teacher on the unmasked input (JEPA / data2vec)
``equivalence``         two observations of the same stimulus map to the same
                        embedding (needs only "these trials share a stimulus")
``signal_recon``        reconstruct hidden raw patches (the D1 objective; control)
``paired_contrastive``  cross-modal contrastive on the few labelled pairs, if any
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from metaalign.encoder import Deltas, SourceEncoder, apply_deltas_to_input, contrastive, target_head


@dataclass
class InnerContext:
    teacher: SourceEncoder | None = None
    mask_ratio: float = 0.5
    generator: torch.Generator | None = None
    temperature: float = 0.1
    extra: dict = field(default_factory=dict)


def token_mask(b: int, c: int, p: int, ratio: float, generator: torch.Generator | None, device) -> torch.Tensor:
    m = torch.rand(b, c, p, generator=generator) < ratio
    return m.to(device)


def _detached(deltas: Deltas | None) -> Deltas | None:
    return None if deltas is None else {k: v.detach() for k, v in deltas.items()}


def latent_mask(model: SourceEncoder, deltas: Deltas | None, batch: dict, ctx: InnerContext) -> torch.Tensor:
    x, coords = batch["x"], batch["coords"]
    p = model.tokenizer.n_patches(x.size(-1))
    mask = token_mask(x.size(0), x.size(1), p, ctx.mask_ratio, ctx.generator, x.device)
    with torch.no_grad():
        teacher = ctx.teacher if ctx.teacher is not None else model
        target = F.layer_norm(teacher.tokens(x, coords, _detached(deltas)), (model.d,))
    pred = model.predictor(model.tokens(x, coords, deltas, mask=mask))
    return F.smooth_l1_loss(pred[mask], target[mask])


def equivalence(model: SourceEncoder, deltas: Deltas | None, batch: dict, ctx: InnerContext) -> torch.Tensor:
    """batch["x_a"], batch["x_b"]: (B, C, T), row i of both shows the same stimulus."""
    za = F.normalize(model(batch["x_a"], batch["coords"], deltas), dim=-1)
    zb = F.normalize(model(batch["x_b"], batch["coords"], deltas), dim=-1)
    logits = za @ zb.t() / ctx.temperature
    labels = torch.arange(za.size(0), device=za.device)
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels)) / 2


def signal_recon(model: SourceEncoder, deltas: Deltas | None, batch: dict, ctx: InnerContext) -> torch.Tensor:
    x, coords = batch["x"], batch["coords"]
    p = model.tokenizer.n_patches(x.size(-1))
    mask = token_mask(x.size(0), x.size(1), p, ctx.mask_ratio, ctx.generator, x.device)
    pred = model.recon(model.tokens(x, coords, deltas, mask=mask))  # (B, C, P, patch)
    xa = apply_deltas_to_input(x, deltas)[..., : p * model.tokenizer.patch].reshape(*pred.shape)
    return F.mse_loss(pred[mask], xa[mask])


def paired_contrastive(model: SourceEncoder, deltas: Deltas | None, batch: dict, ctx: InnerContext) -> torch.Tensor:
    emb = model(batch["x"], batch["coords"], deltas)
    return contrastive(emb, target_head(batch["y"], deltas), model.scale)


OBJECTIVES = {
    "latent_mask": latent_mask,
    "equivalence": equivalence,
    "signal_recon": signal_recon,
    "paired_contrastive": paired_contrastive,
}
