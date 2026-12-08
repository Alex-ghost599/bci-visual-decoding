"""Data loading and deterministic splits for the THINGS-EEG2 ATM release.

The release stores one array per subject:
    training: (16540, 4, 63, 250)
    test:     (200, 80, 63, 250)
Condition order is concept-major, then the 10 images per concept. Each training
image has four repetitions; each test image has 80 repetitions.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def mask_time_window(
    data: np.ndarray, times: np.ndarray, window: list[float] | None
) -> np.ndarray:
    """Zero samples outside a stimulus-relative window.

    This is a controlled masking ablation; the input tensor length is unchanged.
    """
    if not window:
        return data
    if len(window) != 2 or window[0] >= window[1]:
        raise ValueError(f"Invalid time window: {window}")
    times = np.asarray(times, dtype=np.float32)
    mask = (times >= float(window[0])) & (times <= float(window[1]))
    if not mask.any():
        raise ValueError(f"Time window {window} selects no samples")
    out = np.zeros_like(data)
    out[..., mask] = data[..., mask]
    return out


def select_channels(
    data: np.ndarray, ch_names: list[str], channels: list[str] | None
) -> tuple[np.ndarray, list[str]]:
    """Select a predefined channel subset and fail if a name is missing."""
    if not channels:
        return data, ch_names
    missing = [name for name in channels if name not in ch_names]
    if missing:
        raise ValueError(f"Channels missing from the recording: {missing}")
    indices = [ch_names.index(name) for name in channels]
    return data[:, :, indices, :], [ch_names[index] for index in indices]


def subject_index(subject: str) -> int:
    """Map sub-01 .. sub-10 to 0 .. 9 for the subject embedding."""
    digits = "".join(ch for ch in subject if ch.isdigit())
    if not digits:
        raise ValueError(f"Cannot parse subject id: {subject}")
    index = int(digits) - 1
    if not 0 <= index < 10:
        raise ValueError(f"Subject out of range: {subject}")
    return index


def load_eeg(path: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    record = np.load(path, allow_pickle=True)
    if isinstance(record, np.ndarray) and record.shape == ():
        record = record.item()
    if not isinstance(record, dict):
        raise TypeError(f"Unexpected EEG record in {path}: {type(record)}")
    data = np.asarray(record["preprocessed_eeg_data"], dtype=np.float32)
    times = np.asarray(record.get("times", []), dtype=np.float32)
    channels = [str(ch) for ch in record.get("ch_names", [])]
    if data.ndim != 4:
        raise ValueError(f"Expected 4-D EEG data in {path}, got {data.shape}")
    # The release stores 300 times including pre-stimulus samples, while the
    # preprocessed tensor stores the last 250 samples (0 to 0.996 s).
    if times.ndim == 1 and times.size >= data.shape[-1]:
        times = times[-data.shape[-1] :]
    return data, times, channels


def load_features(path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    record = torch.load(path, map_location="cpu")
    if not isinstance(record, dict) or "img_features" not in record:
        raise TypeError(f"Unexpected feature record in {path}: {type(record)}")
    image = record["img_features"].float().contiguous()
    text = record.get("text_features")
    if text is None:
        raise KeyError(f"text_features missing from {path}")
    text = text.float().contiguous()
    return image, text


@dataclass(frozen=True)
class Split:
    train_concepts: np.ndarray
    val_concepts: np.ndarray


def make_split(
    n_concepts: int, n_val: int, seed: int, subject: str, shared: bool = False
) -> Split:
    """Hold out whole concepts; shared=True uses one global concept split."""
    rng = np.random.RandomState(seed if shared else seed + subject_index(subject))
    permutation = rng.permutation(n_concepts)
    val = np.sort(permutation[:n_val])
    train = np.sort(permutation[n_val:])
    return Split(train_concepts=train, val_concepts=val)


class EEGDataset(Dataset):
    """Index a flattened EEG array without copying all training trials."""

    def __init__(
        self,
        eeg: torch.Tensor,
        sample_indices: np.ndarray,
        image_indices: np.ndarray,
        text_indices: np.ndarray,
        image_features: torch.Tensor,
        text_features: torch.Tensor,
        repetition_mode: str = "individual",
        seed: int = 0,
        channel_dropout: float = 0.0,
        noise_std: float = 0.0,
    ) -> None:
        if repetition_mode not in {"individual", "average_random"}:
            raise ValueError(f"Unknown repetition_mode: {repetition_mode}")
        self.eeg = eeg
        self.sample_indices = torch.from_numpy(sample_indices.astype(np.int64))
        self.image_indices = torch.from_numpy(image_indices.astype(np.int64))
        self.text_indices = torch.from_numpy(text_indices.astype(np.int64))
        self.image_features = image_features
        self.text_features = text_features
        self.repetition_mode = repetition_mode
        self.channel_dropout = float(channel_dropout)
        if not 0.0 <= self.channel_dropout < 1.0:
            raise ValueError("channel_dropout must be in [0, 1)")
        self.noise_std = float(noise_std)
        if self.noise_std < 0:
            raise ValueError("noise_std must be non-negative")
        self.rng = np.random.RandomState(seed)

    def __len__(self) -> int:
        return self.sample_indices.numel()

    def __getitem__(self, index: int):
        image = int(self.image_indices[index])
        text = self.text_indices[index]
        if self.repetition_mode == "individual":
            eeg = self.eeg[self.sample_indices[index]]
        else:
            # Match test-time averaging: each draw uses a random non-empty
            # subset of the four repetitions and averages it at waveform level.
            start = image * 4
            count = int(self.rng.randint(1, 5))
            reps = self.rng.choice(4, size=count, replace=False)
            eeg = self.eeg[start : start + 4][torch.from_numpy(reps)].mean(dim=0)
        if self.channel_dropout > 0:
            keep = (torch.rand(eeg.size(0)) >= self.channel_dropout).to(eeg.dtype)
            eeg = eeg * keep[:, None]
        if self.noise_std > 0:
            eeg = eeg + torch.randn_like(eeg) * self.noise_std
        return eeg.float(), _image_target(self.image_features, image, self.rng), self.text_features[text], image


def build_training_dataset(
    data: np.ndarray,
    image_features: torch.Tensor,
    text_features: torch.Tensor,
    concepts: np.ndarray,
    repetition_mode: str = "individual",
    seed: int = 0,
    channel_dropout: float = 0.0,
    noise_std: float = 0.0,
) -> EEGDataset:
    """Flatten (concept, image, repetition) into training samples."""
    n_images = 10
    n_reps = 4
    concept_grid = concepts[:, None, None]
    image_grid = np.arange(n_images)[None, :, None]
    rep_grid = np.arange(n_reps)[None, None, :]
    image_indices = (concept_grid * n_images + image_grid)  # (C, 10, 1)
    sample_indices = (image_indices * n_reps + rep_grid)  # (C, 10, 4)

    sample_indices = sample_indices.reshape(-1)
    image_indices = np.broadcast_to(image_indices, sample_indices.reshape(len(concepts), n_images, n_reps).shape).reshape(-1)
    text_indices = np.repeat(concepts, n_images * n_reps)

    eeg = torch.from_numpy(data.reshape(-1, data.shape[2], data.shape[3]))
    return EEGDataset(
        eeg,
        sample_indices,
        image_indices,
        text_indices,
        image_features,
        text_features,
        repetition_mode=repetition_mode,
        seed=seed,
        channel_dropout=channel_dropout,
        noise_std=noise_std,
    )


def _image_target(image_features: torch.Tensor, image: int, rng: np.random.RandomState):
    if image_features.dim() == 3:
        choice = int(rng.randint(0, image_features.size(1)))
        return image_features[image, choice]
    return image_features[image]


class ImageDataset(Dataset):
    """One item per image; useful for unique-image/concept batch samplers."""

    def __init__(
        self,
        eeg: torch.Tensor,
        image_ids: np.ndarray,
        image_features: torch.Tensor,
        text_features: torch.Tensor,
        repetition_mode: str = "individual",
        seed: int = 0,
        channel_dropout: float = 0.0,
        noise_std: float = 0.0,
    ) -> None:
        self.eeg = eeg
        self.image_ids = np.asarray(image_ids, dtype=np.int64)
        self.image_features = image_features
        self.text_features = text_features
        self.repetition_mode = repetition_mode
        self.channel_dropout = float(channel_dropout)
        self.noise_std = float(noise_std)
        self.rng = np.random.RandomState(seed)

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, index: int):
        image = int(self.image_ids[index])
        text = image // 10
        if self.repetition_mode == "average_random":
            count = int(self.rng.randint(1, 5))
            reps = self.rng.choice(4, size=count, replace=False)
            eeg = self.eeg[image * 4 : image * 4 + 4][torch.from_numpy(reps)].mean(dim=0)
        else:
            rep = int(self.rng.randint(0, 4))
            eeg = self.eeg[image * 4 + rep]
        if self.channel_dropout > 0:
            keep = (torch.rand(eeg.size(0)) >= self.channel_dropout).to(eeg.dtype)
            eeg = eeg * keep[:, None]
        if self.noise_std > 0:
            eeg = eeg + torch.randn_like(eeg) * self.noise_std
        return eeg.float(), _image_target(self.image_features, image, self.rng), self.text_features[text], image


class ImageBatchSampler:
    """Batch sampler with unique-image or unique-concept batches."""

    def __init__(
        self,
        image_ids: np.ndarray,
        concepts: np.ndarray,
        batch_size: int,
        mode: str,
        seed: int = 0,
        repeats: int = 1,
    ):
        if mode not in {"unique_image", "unique_concept"}:
            raise ValueError(f"Unknown batch sampling mode: {mode}")
        self.image_ids = np.asarray(image_ids, dtype=np.int64)
        self.concepts = np.asarray(concepts, dtype=np.int64)
        self.batch_size = int(batch_size)
        self.mode = mode
        self.seed = int(seed)
        self.repeats = max(1, int(repeats))
        self.epoch = 0

    def __iter__(self):
        rng = np.random.RandomState(self.seed + self.epoch)
        self.epoch += 1
        if self.mode == "unique_image":
            # Yield dataset indices; ImageDataset maps them to image ids.
            for _ in range(self.repeats):
                order = rng.permutation(len(self.image_ids))
                for start in range(0, len(order), self.batch_size):
                    batch = order[start : start + self.batch_size]
                    if len(batch) == self.batch_size:
                        yield batch.tolist()
        else:
            for _ in range(self.repeats):
                concepts = rng.permutation(self.concepts)
                for start in range(0, len(concepts), self.batch_size):
                    chunk = concepts[start : start + self.batch_size]
                    if len(chunk) != self.batch_size:
                        continue
                    # ImageDataset stores selected concepts in concept-major order.
                    yield [
                        int(np.where(self.concepts == c)[0][0]) * 10 + int(rng.randint(0, 10))
                        for c in chunk
                    ]

    def __len__(self):
        if self.mode == "unique_image":
            return (len(self.image_ids) // self.batch_size) * self.repeats
        return (len(self.concepts) // self.batch_size) * self.repeats


def build_image_dataset(
    data: np.ndarray,
    image_features: torch.Tensor,
    text_features: torch.Tensor,
    concepts: np.ndarray,
    repetition_mode: str = "individual",
    seed: int = 0,
    channel_dropout: float = 0.0,
    noise_std: float = 0.0,
) -> ImageDataset:
    image_ids = (concepts[:, None] * 10 + np.arange(10)[None, :]).reshape(-1)
    eeg = torch.from_numpy(data.reshape(-1, data.shape[2], data.shape[3]))
    return ImageDataset(
        eeg,
        image_ids,
        image_features,
        text_features,
        repetition_mode=repetition_mode,
        seed=seed,
        channel_dropout=channel_dropout,
        noise_std=noise_std,
    )


def build_validation(
    data: np.ndarray,
    image_features: torch.Tensor,
    val_concepts: np.ndarray,
    gallery_image: int,
    query_images: list[int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Average repetitions per query and use one image per concept as gallery."""
    queries = np.asarray(query_images, dtype=np.int64)
    selected = data[val_concepts[:, None] * 10 + queries[None, :]]  # (C, Q, R, Ch, T)
    eeg = selected.mean(axis=2)  # (C, Q, Ch, T)
    labels = np.repeat(np.arange(len(val_concepts)), len(queries))
    eeg = torch.from_numpy(eeg.reshape(-1, eeg.shape[-2], eeg.shape[-1]).copy())
    gallery = image_features[val_concepts * 10 + gallery_image]
    return eeg, gallery, torch.from_numpy(labels.astype(np.int64))


def build_test(
    data: np.ndarray,
    image_features: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Average the 80 test repetitions, matching the reference protocol."""
    eeg = data.mean(axis=1)  # (200, Ch, T)
    labels = np.arange(len(data), dtype=np.int64)
    return (
        torch.from_numpy(eeg.copy()),
        image_features,
        torch.from_numpy(labels),
    )


class JointDataset(Dataset):
    """Joint dataset over subjects; EEG is stored as float16 per subject."""

    def __init__(
        self,
        data_list: list[torch.Tensor],
        image_ids: np.ndarray,
        image_features: torch.Tensor,
        text_features: torch.Tensor,
        repetition_mode: str = "individual",
        seed: int = 0,
        channel_dropout: float = 0.0,
        noise_std: float = 0.0,
    ) -> None:
        self.data_list = data_list
        self.image_ids = np.asarray(image_ids, dtype=np.int64)
        self.image_features = image_features
        self.text_features = text_features
        self.repetition_mode = repetition_mode
        self.channel_dropout = float(channel_dropout)
        self.noise_std = float(noise_std)
        self.rng = np.random.RandomState(seed)
        self.n_subjects = len(data_list)
        self.n_images = len(self.image_ids)

    def __len__(self) -> int:
        return self.n_subjects * self.n_images

    def __getitem__(self, index: int):
        subject = index // self.n_images
        position = index % self.n_images
        image = int(self.image_ids[position])
        text = image // 10
        if self.repetition_mode == "average_random":
            count = int(self.rng.randint(1, 5))
            reps = self.rng.choice(4, size=count, replace=False)
            eeg = self.data_list[subject][image * 4 : image * 4 + 4][
                torch.from_numpy(reps)
            ].mean(dim=0)
        else:
            rep = int(self.rng.randint(0, 4))
            eeg = self.data_list[subject][image * 4 + rep]
        eeg = eeg.float()
        if self.channel_dropout > 0:
            keep = (torch.rand(eeg.size(0)) >= self.channel_dropout).to(eeg.dtype)
            eeg = eeg * keep[:, None]
        if self.noise_std > 0:
            eeg = eeg + torch.randn_like(eeg) * self.noise_std
        return eeg, _image_target(self.image_features, image, self.rng), self.text_features[text], image, subject


class JointBatchSampler:
    """One image per batch, random subject per image, repeated per epoch."""

    def __init__(self, n_images: int, batch_size: int, n_subjects: int, repeats: int = 10, seed: int = 0):
        self.n_images = int(n_images)
        self.batch_size = int(batch_size)
        self.n_subjects = int(n_subjects)
        self.repeats = int(repeats)
        self.seed = int(seed)
        self.epoch = 0

    def __iter__(self):
        rng = np.random.RandomState(self.seed + self.epoch)
        self.epoch += 1
        for _ in range(self.repeats):
            order = rng.permutation(self.n_images)
            for start in range(0, len(order), self.batch_size):
                chunk = order[start : start + self.batch_size]
                if len(chunk) != self.batch_size:
                    continue
                subjects = rng.randint(0, self.n_subjects, size=len(chunk))
                yield [int(s) * self.n_images + int(p) for s, p in zip(subjects, chunk)]

    def __len__(self):
        return (self.n_images // self.batch_size) * self.repeats


def build_joint_dataset(
    data_list: list[torch.Tensor],
    image_features: torch.Tensor,
    text_features: torch.Tensor,
    concepts: np.ndarray,
    repetition_mode: str = "individual",
    seed: int = 0,
    channel_dropout: float = 0.0,
    noise_std: float = 0.0,
) -> JointDataset:
    image_ids = (concepts[:, None] * 10 + np.arange(10)[None, :]).reshape(-1)
    return JointDataset(
        data_list,
        image_ids,
        image_features,
        text_features,
        repetition_mode=repetition_mode,
        seed=seed,
        channel_dropout=channel_dropout,
        noise_std=noise_std,
    )


def build_validation_folds(
    data: np.ndarray,
    image_features: torch.Tensor,
    val_concepts: np.ndarray,
    n_folds: int = 10,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Exact-image 200-way validation, one fold per image index."""
    if n_folds < 1 or n_folds > 10:
        raise ValueError(f"n_folds must be in [1, 10], got {n_folds}")
    folds = []
    labels = torch.arange(len(val_concepts), dtype=torch.int64)
    for image_index in range(n_folds):
        selected = data[val_concepts * 10 + image_index]  # (C, R, Ch, T)
        eeg = selected.mean(axis=1)  # (C, Ch, T)
        gallery = image_features[val_concepts * 10 + image_index]
        folds.append(
            (
                torch.from_numpy(eeg.copy()),
                gallery,
                labels.clone(),
            )
        )
    return folds


def data_paths(data_root: Path, subject: str) -> tuple[Path, Path, Path, Path]:
    eeg_dir = data_root / "Preprocessed_data_250Hz" / subject
    return (
        eeg_dir / "preprocessed_eeg_training.npy",
        eeg_dir / "preprocessed_eeg_test.npy",
        data_root / "ViT-H-14_features_train.pt",
        data_root / "ViT-H-14_features_test.pt",
    )


def resolve_data_root(config: dict) -> Path:
    root = os.environ.get("BCI_DATA_ROOT")
    if root:
        return Path(root) / config["data_subdir"]
    raise RuntimeError("BCI_DATA_ROOT is not set; point it at the directory containing things-eeg2")
