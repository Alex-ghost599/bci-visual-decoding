"""Retrieval metrics and aggregation helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import torch


@torch.no_grad()
def retrieval_metrics(
    eeg_features: torch.Tensor,
    gallery_features: torch.Tensor,
    labels: torch.Tensor,
    logit_scale: torch.Tensor,
    batch_size: int = 256,
) -> dict:
    """Return Top-1, Top-5, and the rank of the correct gallery item."""
    ranks: list[torch.Tensor] = []
    for start in range(0, eeg_features.size(0), batch_size):
        chunk = eeg_features[start : start + batch_size]
        targets = labels[start : start + batch_size]
        logits = logit_scale * chunk @ gallery_features.t()
        order = torch.argsort(logits, dim=1, descending=True)
        matches = order.eq(targets[:, None])
        rank = matches.float().argmax(dim=1) + 1
        ranks.append(rank.cpu())
    rank_tensor = torch.cat(ranks)
    return {
        "n": int(rank_tensor.numel()),
        "top1": float((rank_tensor <= 1).float().mean().item()),
        "top5": float((rank_tensor <= 5).float().mean().item()),
        "ranks": rank_tensor.tolist(),
    }


def mean_std(values: Iterable[float]) -> dict:
    array = np.asarray(list(values), dtype=np.float64)
    if array.size == 0:
        return {"mean": None, "std": None, "n": 0}
    return {
        "mean": float(array.mean()),
        "std": float(array.std(ddof=1)) if array.size > 1 else 0.0,
        "n": int(array.size),
    }


def load_metrics(run_dir: Path) -> list[dict]:
    rows = []
    for path in sorted(run_dir.glob("sub-*/final/metrics.json")):
        with path.open(encoding="utf-8") as handle:
            rows.append(json.load(handle))
    return rows


def aggregate(run_dir: Path) -> dict:
    rows = load_metrics(run_dir)
    summary = {
        "run": str(run_dir),
        "subjects": len(rows),
        "top1": mean_std(row["test"]["top1"] for row in rows),
        "top5": mean_std(row["test"]["top5"] for row in rows),
        "per_subject": [
            {
                "subject": row["subject"],
                "top1": row["test"]["top1"],
                "top5": row["test"]["top5"],
                "best_epoch": row.get("best_epoch"),
                "train_seconds": row.get("train_seconds"),
            }
            for row in rows
        ],
    }
    return summary
