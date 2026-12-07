"""Loading the compact float16 THINGS-EEG2 store written by ``bci.compact_eeg``.

Layout under ``root`` (one directory per subject)::

    sub-XX/eeg_training_f16.npy  (16540 images, 4 reps, 63 ch, 250 samples)
    sub-XX/eeg_test_f16.npy      (200 images, 80 reps, 63 ch, 250 samples)
    ViT-H-14_features_train.pt   {"img_features": (16540, 1024), "text_features": (1654, 1024)}
    ViT-H-14_features_test.pt    {"img_features": (200, 1024), ...}

Training images are concept-major: image ``i`` belongs to concept ``i // 10``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

IMAGES_PER_CONCEPT = 10
N_TRAIN_CONCEPTS = 1654


@dataclass
class SubjectData:
    name: str
    train: torch.Tensor  # (16540, 4, C, T) float16, CPU
    test: torch.Tensor  # (200, 80, C, T) float16, CPU


@dataclass
class Features:
    train_img: torch.Tensor  # (16540, D) float32
    train_txt: torch.Tensor  # (1654, D) float32
    test_img: torch.Tensor  # (200, D) float32


def load_subject(root: Path, subject: str, pin: bool = False) -> SubjectData:
    def _load(name: str) -> torch.Tensor:
        array = np.load(root / subject / name, mmap_mode="r")
        tensor = torch.from_numpy(np.ascontiguousarray(array))
        return tensor.pin_memory() if pin else tensor

    return SubjectData(subject, _load("eeg_training_f16.npy"), _load("eeg_test_f16.npy"))


def load_features(root: Path) -> Features:
    train = torch.load(root / "ViT-H-14_features_train.pt", map_location="cpu", weights_only=True)
    test = torch.load(root / "ViT-H-14_features_test.pt", map_location="cpu", weights_only=True)
    return Features(
        train_img=train["img_features"].float().contiguous(),
        train_txt=train["text_features"].float().contiguous(),
        test_img=test["img_features"].float().contiguous(),
    )


def concept_split(seed: int, n_val: int) -> tuple[np.ndarray, np.ndarray]:
    """Shared concept split; identical to bci.data.make_split(..., shared=True)."""
    permutation = np.random.RandomState(seed).permutation(N_TRAIN_CONCEPTS)
    return np.sort(permutation[n_val:]), np.sort(permutation[:n_val])


def images_of(concepts: np.ndarray) -> np.ndarray:
    return (concepts[:, None] * IMAGES_PER_CONCEPT + np.arange(IMAGES_PER_CONCEPT)[None, :]).reshape(-1)


def random_rep_average(x: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Average a random non-empty subset of repetitions per item (E2 recipe).

    x: (B, R, C, T) -> (B, C, T). Subset size is uniform on 1..R.
    """
    batch, reps = x.shape[:2]
    counts = torch.randint(1, reps + 1, (batch,), generator=generator)
    order = torch.argsort(torch.rand(batch, reps, generator=generator), dim=1)
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(reps).expand(batch, reps))
    weights = (rank < counts[:, None]).float() / counts[:, None].float()
    weights = weights.to(x.device)
    return torch.einsum("br,brct->bct", weights, x.float())


def fold_queries(
    data: torch.Tensor, concepts: np.ndarray, image_in_concept: int
) -> tuple[torch.Tensor, np.ndarray]:
    """Repetition-averaged EEG for one image per concept (Alex's validation fold)."""
    images = concepts * IMAGES_PER_CONCEPT + image_in_concept
    return data[torch.from_numpy(images)].float().mean(dim=1), images
