"""Train and evaluate the ATM-S retrieval baseline for one or more subjects.

Protocol:
1. Selection stage: train on 1,454 of the 1,654 training concepts and select the
   epoch on 200 held-out concepts. With `protocol.validation_folds=10`, each
   image index 0..9 is used as a separate exact-image 200-way fold; the mean of
   the ten folds is used for early stopping. `validation_folds=1` keeps the old
   image-0-only behavior for compatibility.
2. Final stage: retrain from scratch on all 1,654 training concepts for the
   selected number of epochs, then evaluate once on the 200 official test
   images. Test repetitions are averaged exactly as in the reference protocol.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from bci.data import (
    build_test,
    build_image_dataset,
    build_training_dataset,
    build_validation,
    build_validation_folds,
    data_paths,
    load_eeg,
    load_features,
    mask_time_window,
    select_channels,
    make_split,
    resolve_data_root,
    ImageBatchSampler,
    subject_index,
)
from bci.metrics import retrieval_metrics
from bci.model import ATMS, ClipLoss, EEGProject, ImageProjector


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--subjects", required=True, help="Comma-separated subject ids")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--final-epochs", type=int, default=None, help="Skip selection and use this epoch count")
    parser.add_argument("--stage", choices=["both", "select", "final"], default="both")
    parser.add_argument("--max-batches", type=int, default=None, help="Debug limit per epoch")
    return parser.parse_args()


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    tmp.replace(path)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def build_model(config: dict):
    model_config = config["model"]
    if model_config.get("architecture", "atms") == "eegproject":
        return EEGProject(
            num_channels=model_config["num_channels"],
            seq_len=model_config["seq_len"],
            proj_dim=1024,
            variant=model_config.get("variant", "linear"),
            dropout=model_config.get("dropout", 0.5),
        )
    return ATMS(
        num_subjects=model_config["num_subjects"],
        num_channels=model_config["num_channels"],
        seq_len=model_config["seq_len"],
        d_model=model_config["d_model"],
        n_heads=model_config["n_heads"],
        d_ff=model_config["d_ff"],
        dropout=model_config["dropout"],
        layers=model_config["layers"],
        strip_subject_token=bool(model_config.get("strip_subject_token", False)),
        subject_adapter=bool(model_config.get("subject_adapter", False)),
        image_dim=int(model_config.get("image_dim", 1024)),
    )


def train_one_epoch(
    model: ATMS,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    subject_id: int,
    config: dict,
    image_projector=None,
) -> float:
    model.train()
    loss_fn = ClipLoss()
    alpha = float(config["train"]["alpha"])
    grad_clip = float(config["train"]["grad_clip"])
    normalize = bool(config["train"].get("normalize_features", False))
    exp_scale = bool(config["train"].get("logit_scale_exp", False))
    aux_mse = float(config["train"].get("aux_mse_weight", 0.0))
    log_every = int(config["train"]["log_every"])
    max_batches = config["train"].get("max_batches")
    total_loss = 0.0
    total_batches = 0
    started = time.time()

    for batch_index, batch in enumerate(loader, start=1):
        if len(batch) == 5:
            eeg, image_features, text_features, image_ids, subject_ids = batch
            subject_ids = subject_ids.to(device)
        else:
            eeg, image_features, text_features, image_ids = batch
            subject_ids = None
        eeg = eeg.to(device, non_blocking=True)
        image_features = image_features.to(device, non_blocking=True)
        text_features = text_features.to(device, non_blocking=True)
        original_image_features = image_features
        if image_projector is not None:
            image_features = image_projector(image_features)
        if subject_ids is None:
            subject_ids = torch.full((eeg.size(0),), subject_id, dtype=torch.long, device=device)

        optimizer.zero_grad(set_to_none=True)
        embeddings = model(eeg, subject_ids)
        scale = model.logit_scale.exp().clamp(max=100.0) if exp_scale else model.logit_scale
        multi_positive = bool(config["train"].get("multi_positive", False))
        image_loss = loss_fn(
            embeddings,
            image_features,
            scale,
            image_ids=image_ids.to(device) if multi_positive else None,
            normalize=normalize,
        )
        if bool(config["train"].get("visual_only", False)):
            loss = image_loss
        else:
            text_loss = loss_fn(embeddings, text_features, scale, normalize=normalize)
            loss = alpha * image_loss + (1.0 - alpha) * text_loss
        if aux_mse > 0:
            eeg_n = torch.nn.functional.normalize(embeddings, dim=1)
            img_n = torch.nn.functional.normalize(image_features, dim=1)
            loss = loss + aux_mse * torch.nn.functional.mse_loss(eeg_n, img_n)
        preserve = float(config.get("image_projection", {}).get("preserve_weight", 0.0))
        if image_projector is not None and preserve > 0:
            loss = loss + preserve * torch.nn.functional.mse_loss(
                image_features, original_image_features
            )
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        total_loss += float(loss.detach().item())
        total_batches += 1
        if log_every and batch_index % log_every == 0:
            elapsed = time.time() - started
            print(
                f"  batch {batch_index}/{len(loader)} loss={total_loss / total_batches:.4f} "
                f"elapsed={elapsed:.1f}s",
                flush=True,
            )
        if max_batches and batch_index >= int(max_batches):
            break

    return total_loss / max(total_batches, 1)


@torch.no_grad()
def evaluate(
    model: ATMS,
    eeg: torch.Tensor,
    gallery: torch.Tensor,
    labels: torch.Tensor,
    device: torch.device,
    subject_id: int,
    batch_size: int = 256,
) -> dict:
    model.eval()
    gallery = gallery.to(device).float()
    embeddings = []
    for start in range(0, eeg.size(0), batch_size):
        chunk = eeg[start : start + batch_size].to(device)
        subject_ids = torch.full((chunk.size(0),), subject_id, dtype=torch.long, device=device)
        embeddings.append(model(chunk, subject_ids).float())
    embeddings = torch.cat(embeddings, dim=0)
    return retrieval_metrics(embeddings, gallery, labels.to(device), model.logit_scale.detach())


def make_loader(dataset, batch_size: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )


def build_projector(config: dict, device: torch.device):
    spec = config.get("image_projection", {})
    if not spec.get("enabled", False):
        return None
    return ImageProjector(
        dim=1024,
        hidden=int(spec.get("hidden", 1024)),
        dropout=float(spec.get("dropout", 0.3)),
    ).to(device)


def make_scheduler(optimizer, config: dict, total_epochs: int):
    if not config["train"].get("cosine_schedule", False):
        return None
    warmup = int(config["train"].get("warmup_epochs", 0))
    def lr_lambda(epoch):
        if warmup > 0 and epoch < warmup:
            return float(epoch + 1) / float(warmup)
        progress = (epoch - warmup) / max(1, total_epochs - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def build_loader(
    data: np.ndarray,
    image_features: torch.Tensor,
    text_features: torch.Tensor,
    concepts: np.ndarray,
    config: dict,
    seed: int,
) -> DataLoader:
    batch_size = int(config["train"]["batch_size"])
    sampling = config["train"].get("batch_sampling")
    if sampling in {"unique_image", "unique_concept"}:
        dataset = build_image_dataset(
            data,
            image_features,
            text_features,
            concepts,
            repetition_mode=config["train"].get("repetition_mode", "individual"),
            seed=seed,
            channel_dropout=float(config["train"].get("channel_dropout", 0.0)),
            noise_std=float(config["train"].get("noise_std", 0.0)),
        )
        image_ids = (concepts[:, None] * 10 + np.arange(10)[None, :]).reshape(-1)
        sampler = ImageBatchSampler(
            image_ids,
            concepts,
            batch_size,
            sampling,
            seed,
            repeats=int(config["train"].get("batch_repeats", 1)),
        )
        return DataLoader(
            dataset,
            batch_sampler=sampler,
            num_workers=0,
            pin_memory=torch.cuda.is_available(),
        )
    dataset = build_training_dataset(
        data,
        image_features,
        text_features,
        concepts,
        repetition_mode=config["train"].get("repetition_mode", "individual"),
        seed=seed,
        channel_dropout=float(config["train"].get("channel_dropout", 0.0)),
        noise_std=float(config["train"].get("noise_std", 0.0)),
    )
    return make_loader(dataset, batch_size)


def resolve_feature_path(value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = Path(os.environ.get("BCI_ROOT", ".")) / path
    return path


def load_target_features(config: dict, role: str, official_path: Path, n_concepts: int):
    custom = config["train"].get(f"image_features_{role}")
    if custom:
        payload = torch.load(resolve_feature_path(custom), map_location="cpu", weights_only=False)
        image_features = payload["img_features"].float()
        text_features = payload.get("text_features")
        if text_features is None:
            text_features = torch.zeros((n_concepts, 1024), dtype=torch.float32)
        return image_features, text_features.float()
    return load_features(official_path)


def load_val_features(config: dict, official_path: Path, n_concepts: int):
    custom = config["train"].get("val_image_features")
    if custom:
        payload = torch.load(resolve_feature_path(custom), map_location="cpu", weights_only=False)
        return payload["img_features"].float()
    return load_features(official_path)[0]


def run_selection(
    subject: str,
    config: dict,
    data_root: Path,
    output_dir: Path,
    max_epochs: int,
    max_batches: int | None = None,
) -> tuple[int, dict]:
    seed = int(config["protocol"]["seed"]) + subject_index(subject)
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if max_batches:
        config["train"]["max_batches"] = max_batches

    train_path, _, train_features_path, _ = data_paths(data_root, subject)
    print(f"[{subject}] loading training EEG from {train_path}", flush=True)
    data, times, channels = load_eeg(train_path)
    data = mask_time_window(data, times, config.get("time_window"))
    data, channels = select_channels(data, channels, config.get("channels"))
    if data.shape[2] != config["model"]["num_channels"]:
        raise ValueError(f"Unexpected channel count for {subject}: {data.shape}")
    image_features, text_features = load_target_features(
        config, "train", train_features_path, data.shape[0] // 10
    )
    if image_features.shape[0] != data.shape[0]:
        raise ValueError(f"Image features do not align with training images: {image_features.shape}")
    print(
        f"[{subject}] EEG={tuple(data.shape)} channels={len(channels)} "
        f"image_features={tuple(image_features.shape)} text_features={tuple(text_features.shape)}",
        flush=True,
    )

    split = make_split(
        n_concepts=data.shape[0] // 10,
        n_val=int(config["protocol"]["n_val_concepts"]),
        seed=int(config["protocol"]["seed"]),
        subject=subject,
    )
    train_dataset = build_training_dataset(
        data,
        image_features,
        text_features,
        split.train_concepts,
        repetition_mode=config["train"].get("repetition_mode", "individual"),
        seed=seed,
        channel_dropout=float(config["train"].get("channel_dropout", 0.0)),
        noise_std=float(config["train"].get("noise_std", 0.0)),
    )
    val_features = load_val_features(
        config, train_features_path, data.shape[0] // 10
    )
    n_folds = int(config["protocol"].get("validation_folds", 1))
    if n_folds > 1:
        val_folds = build_validation_folds(
            data, val_features, split.val_concepts, n_folds=n_folds
        )
    else:
        val_folds = [
            build_validation(
                data,
                val_features,
                split.val_concepts,
                gallery_image=int(config["protocol"]["val_gallery_image"]),
                query_images=[int(value) for value in config["protocol"]["val_query_images"]],
            )
        ]
    val_img0 = val_folds[0]
    total_val = sum(fold[0].size(0) for fold in val_folds)
    print(
        f"[{subject}] selection train={len(train_dataset)} val={total_val} folds={len(val_folds)} "
        f"train_concepts={len(split.train_concepts)} val_concepts={len(split.val_concepts)}",
        flush=True,
    )

    image_projector = build_projector(config, device)
    if image_projector is not None:
        with torch.no_grad():
            val_folds = [
                (eeg, image_projector(gallery.to(device)).cpu(), labels)
                for eeg, gallery, labels in val_folds
            ]
    loader = build_loader(
        data, image_features, text_features, split.train_concepts, config, seed
    )
    model = build_model(config).to(device)
    optimizer = torch.optim.AdamW(
        list(model.parameters()) + (list(image_projector.parameters()) if image_projector else []),
        lr=float(config["train"]["lr"]),
        weight_decay=float(config["train"]["weight_decay"]),
    )
    scheduler = make_scheduler(optimizer, config, max_epochs)
    best = {"top1": -1.0, "top5": -1.0, "epoch": 0, "train_loss": math.inf}
    history = []
    patience = 0
    started = time.time()

    for epoch in range(1, max_epochs + 1):
        train_loss = train_one_epoch(
            model, loader, optimizer, device, subject_index(subject), config, image_projector
        )
        if scheduler is not None:
            scheduler.step()
        fold_metrics = [
            evaluate(model, fold[0], fold[1], fold[2], device, subject_index(subject))
            for fold in val_folds
        ]
        val = {
            "top1": float(np.mean([item["top1"] for item in fold_metrics])),
            "top5": float(np.mean([item["top5"] for item in fold_metrics])),
            "n": int(sum(item["n"] for item in fold_metrics)),
        }
        val_img0_metrics = fold_metrics[0]
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_top1": val["top1"],
            "val_top5": val["top5"],
            "val_n": val["n"],
            "val_img0_top1": val_img0_metrics["top1"],
            "val_img0_top5": val_img0_metrics["top5"],
            "val_folds": len(fold_metrics),
        }
        history.append(record)
        print(
            f"[{subject}] SELECT epoch={epoch} train_loss={train_loss:.4f} "
            f"val_top1={val['top1']:.4f} val_top5={val['top5']:.4f} "
            f"val_img0_top1={val_img0_metrics['top1']:.4f}",
            flush=True,
        )

        improved = (val["top1"], val["top5"]) > (best["top1"], best["top5"])
        if improved:
            best = {
                "top1": val["top1"],
                "top5": val["top5"],
                "epoch": epoch,
                "train_loss": train_loss,
            }
            patience = 0
            save_json(output_dir / "best.json", best)
            torch.save(
                {
                    "model": model.state_dict(),
                    "config": config,
                    "subject": subject,
                    "epoch": epoch,
                    "val": {"top1": val["top1"], "top5": val["top5"]},
                    "image_projector": image_projector.state_dict() if image_projector else None,
                    "val_img0": {"top1": val_img0_metrics["top1"], "top5": val_img0_metrics["top5"]},
                },
                output_dir / "best.pt",
            )
        else:
            patience += 1

        if patience >= int(config["train"]["patience"]):
            print(f"[{subject}] early stopping after {patience} epochs without improvement", flush=True)
            break

    elapsed = time.time() - started
    payload = {
        "subject": subject,
        "stage": "select",
        "seed": seed,
        "best_epoch": best["epoch"],
        "best_val": {"top1": best["top1"], "top5": best["top5"]},
        "val_folds": n_folds,
        "val_img0": {"top1": val_img0_metrics["top1"], "top5": val_img0_metrics["top5"]},
        "epochs_run": len(history),
        "train_seconds": elapsed,
        "history": history,
        "config": config,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": str(device),
    }
    save_json(output_dir / "metrics.json", payload)
    return int(best["epoch"]), payload


def run_final(
    subject: str,
    config: dict,
    data_root: Path,
    output_dir: Path,
    epochs: int,
    max_batches: int | None = None,
    best_epoch: int | None = None,
) -> dict:
    seed = int(config["protocol"]["seed"]) + subject_index(subject)
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if max_batches:
        config["train"]["max_batches"] = max_batches

    train_path, test_path, train_features_path, test_features_path = data_paths(data_root, subject)
    print(f"[{subject}] loading training EEG from {train_path}", flush=True)
    data, times, channels = load_eeg(train_path)
    data = mask_time_window(data, times, config.get("time_window"))
    data, channels = select_channels(data, channels, config.get("channels"))
    image_features, text_features = load_target_features(
        config, "train", train_features_path, data.shape[0] // 10
    )
    image_projector = build_projector(config, device)
    all_concepts = np.arange(data.shape[0] // 10)
    train_dataset = build_training_dataset(
        data,
        image_features,
        text_features,
        all_concepts,
        repetition_mode=config["train"].get("repetition_mode", "individual"),
        seed=seed,
        channel_dropout=float(config["train"].get("channel_dropout", 0.0)),
        noise_std=float(config["train"].get("noise_std", 0.0)),
    )
    print(f"[{subject}] final train={len(train_dataset)} epochs={epochs}", flush=True)

    loader = build_loader(
        data, image_features, text_features, all_concepts, config, seed
    )
    model = build_model(config).to(device)
    optimizer = torch.optim.AdamW(
        list(model.parameters()) + (list(image_projector.parameters()) if image_projector else []),
        lr=float(config["train"]["lr"]),
        weight_decay=float(config["train"]["weight_decay"]),
    )
    scheduler = make_scheduler(optimizer, config, epochs)
    history = []
    started = time.time()
    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(
            model, loader, optimizer, device, subject_index(subject), config, image_projector
        )
        if scheduler is not None:
            scheduler.step()
        history.append({"epoch": epoch, "train_loss": train_loss})
        print(f"[{subject}] FINAL epoch={epoch} train_loss={train_loss:.4f}", flush=True)

    print(f"[{subject}] loading test EEG from {test_path}", flush=True)
    test_data, test_times, test_channels = load_eeg(test_path)
    test_data = mask_time_window(test_data, test_times, config.get("time_window"))
    test_data, _ = select_channels(test_data, test_channels, config.get("channels"))
    test_image_features, _ = load_target_features(
        config, "test", test_features_path, test_data.shape[0] if 'test_data' in locals() else 200
    )
    if image_projector is not None:
        with torch.no_grad():
            test_image_features = image_projector(test_image_features.to(device)).cpu()
    test_eeg, test_gallery, test_labels = build_test(test_data, test_image_features)
    metrics = evaluate(
        model,
        test_eeg,
        test_gallery,
        test_labels,
        device,
        subject_index(subject),
    )
    elapsed = time.time() - started
    payload = {
        "subject": subject,
        "stage": "final",
        "seed": seed,
        "epochs": epochs,
        "best_epoch": best_epoch if best_epoch is not None else epochs,
        "train_seconds": elapsed,
        "test": {"n": metrics["n"], "top1": metrics["top1"], "top5": metrics["top5"]},
        "test_repetitions_averaged": 80,
        "gallery_size": int(test_gallery.size(0)),
        "history": history,
        "config": config,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": str(device),
    }
    save_json(output_dir / "metrics.json", payload)
    save_json(output_dir / "per_image_rank.json", {"ranks": metrics["ranks"]})
    torch.save(
        {
            "model": model.state_dict(),
            "config": config,
            "subject": subject,
            "epochs": epochs,
            "image_projector": image_projector.state_dict() if image_projector else None,
        },
        output_dir / "model.pt",
    )
    print(
        f"[{subject}] TEST top1={metrics['top1']:.4f} top5={metrics['top5']:.4f} "
        f"n={metrics['n']}",
        flush=True,
    )
    return payload


def run_subject(subject: str, config: dict, data_root: Path, subject_dir: Path, args: argparse.Namespace) -> None:
    """Run one subject, skipping completed stages so spot jobs can resume."""
    select_dir = subject_dir / "select"
    final_dir = subject_dir / "final"
    select_metrics = select_dir / "metrics.json"
    final_metrics = final_dir / "metrics.json"

    if final_metrics.exists() and args.stage in ("both", "final"):
        print(f"[{subject}] final metrics already exist; skipping", flush=True)
        return
    if select_metrics.exists() and args.stage == "select":
        print(f"[{subject}] selection metrics already exist; skipping", flush=True)
        return

    best_epoch = None
    if args.final_epochs:
        best_epoch = int(args.final_epochs)
    elif select_metrics.exists():
        with select_metrics.open(encoding="utf-8") as handle:
            best_epoch = int(json.load(handle)["best_epoch"])
        print(f"[{subject}] reusing selected epoch {best_epoch}", flush=True)

    if args.stage in ("both", "select") and best_epoch is None:
        select_dir.mkdir(parents=True, exist_ok=True)
        select_epochs = args.max_epochs or int(config["train"]["max_epochs"])
        best_epoch, _ = run_selection(
            subject, config, data_root, select_dir, select_epochs, args.max_batches
        )

    if args.stage in ("both", "final"):
        if best_epoch is None:
            best_epoch = int(config["train"]["max_epochs"])
        final_dir.mkdir(parents=True, exist_ok=True)
        final_epochs = args.final_epochs or best_epoch
        run_final(
            subject, config, data_root, final_dir, final_epochs, args.max_batches, best_epoch
        )


def main() -> int:
    args = parse_args()
    with open(args.config, encoding="utf-8") as handle:
        config = json.load(handle)
    data_root = resolve_data_root(config)
    output_root = Path(args.output_root) / args.run_id
    subjects = [item.strip() for item in args.subjects.split(",") if item.strip()]
    failures = 0

    for subject in subjects:
        subject_dir = output_root / subject
        subject_dir.mkdir(parents=True, exist_ok=True)
        try:
            print(f"=== {subject} start {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} ===", flush=True)
            run_subject(subject, config, data_root, subject_dir, args)
            print(f"=== {subject} done ===", flush=True)
        except Exception as exc:  # keep other subjects running on a multi-subject worker
            failures += 1
            traceback.print_exc()
            save_json(
                subject_dir / "error.json",
                {"subject": subject, "error": repr(exc), "traceback": traceback.format_exc()},
            )
            print(f"=== {subject} FAILED: {exc} ===", flush=True)

    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
