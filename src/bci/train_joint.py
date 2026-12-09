"""J1: shared-split joint pretraining followed by per-subject fine-tuning."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from bci.data import (
    ImageBatchSampler,
    JointBatchSampler,
    build_image_dataset,
    build_joint_dataset,
    build_test,
    build_validation_folds,
    data_paths,
    load_eeg,
    load_features,
    make_split,
    mask_time_window,
    select_channels,
    subject_index,
)
from bci.metrics import retrieval_metrics
from bci.model import ClipLoss
from bci.train import build_model, load_target_features, load_val_features, make_scheduler, set_seed, train_one_epoch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--subjects", default="sub-01,sub-02,sub-03,sub-04,sub-05,sub-06,sub-07,sub-08,sub-09,sub-10")
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_subject_data(root: Path, subject: str, config: dict):
    train_path, test_path, train_features_path, test_features_path = data_paths(root, subject)
    data, times, channels = load_eeg(train_path)
    data = mask_time_window(data, times, config.get("time_window"))
    data, _ = select_channels(data, channels, config.get("channels"))
    return data, test_path, train_features_path, test_features_path


def data_loader_joint(data_list, features, text_features, concepts, config, seed):
    dataset = build_joint_dataset(
        data_list,
        features,
        text_features,
        concepts,
        repetition_mode=config["train"].get("repetition_mode", "individual"),
        seed=seed,
        channel_dropout=float(config["train"].get("channel_dropout", 0.0)),
        noise_std=float(config["train"].get("noise_std", 0.0)),
    )
    sampler = JointBatchSampler(
        len(dataset.image_ids),
        int(config["train"]["batch_size"]),
        dataset.n_subjects,
        repeats=int(config["train"].get("joint_repeats", 10)),
        seed=seed,
    )
    return DataLoader(dataset, batch_sampler=sampler, num_workers=0, pin_memory=torch.cuda.is_available())


def evaluate_subject(model, data, features, val_concepts, subject_id, config, device):
    folds = build_validation_folds(data, features, val_concepts, n_folds=10)
    metrics = []
    with torch.no_grad():
        model.eval()
        for eeg, gallery, labels in folds:
            embeddings = []
            for start in range(0, eeg.size(0), 256):
                chunk = eeg[start : start + 256].float().to(device)
                ids = torch.full((chunk.size(0),), subject_id, dtype=torch.long, device=device)
                embeddings.append(model(chunk, ids).float().cpu())
            metrics.append(
                retrieval_metrics(
                    torch.cat(embeddings, 0),
                    gallery,
                    labels,
                    model.logit_scale.detach().cpu(),
                )
            )
    return {
        "top1": float(np.mean([m["top1"] for m in metrics])),
        "top5": float(np.mean([m["top5"] for m in metrics])),
        "n": int(sum(m["n"] for m in metrics)),
    }


def evaluate_all(model, subject_data, val_features, val_concepts, device, config):
    results = {}
    for subject, data in subject_data.items():
        results[subject] = evaluate_subject(
            model, data, val_features, val_concepts, subject_index(subject), config, device
        )
    mean1 = float(np.mean([v["top1"] for v in results.values()]))
    mean5 = float(np.mean([v["top5"] for v in results.values()]))
    return {"top1": mean1, "top5": mean5, "subjects": results}


def make_joint_loader(data_list, features, text_features, concepts, config, seed):
    return data_loader_joint(data_list, features, text_features, concepts, config, seed)


def train_joint(
    data_list,
    features,
    text_features,
    concepts,
    config,
    device,
    epochs,
    seed,
):
    set_seed(seed)
    loader = make_joint_loader(data_list, features, text_features, concepts, config, seed)
    model = build_model(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["train"]["lr"]),
        weight_decay=float(config["train"]["weight_decay"]),
    )
    scheduler = make_scheduler(optimizer, config, epochs)
    for epoch in range(1, epochs + 1):
        loss = train_one_epoch(model, loader, optimizer, device, 0, config)
        if scheduler is not None:
            scheduler.step()
        print(f"[joint] epoch={epoch} loss={loss:.4f}", flush=True)
    return model


def main() -> int:
    args = parse_args()
    with open(args.config, encoding="utf-8") as handle:
        config = json.load(handle)
    bci_root = Path(os.environ.get("BCI_ROOT", ""))
    if not bci_root:
        raise SystemExit("BCI_ROOT is not set")
    data_root = bci_root / "data" / config["data_subdir"]
    output_dir = Path(args.output_root) / args.run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    subjects = [s.strip() for s in args.subjects.split(",") if s.strip()]
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    seed = int(config["protocol"]["seed"])
    set_seed(seed)

    print("loading subjects", flush=True)
    data_list = []
    subject_data_np = {}
    test_paths = {}
    features = text_features = None
    for subject in subjects:
        data, test_path, train_features_path, test_features_path = load_subject_data(
            data_root, subject, config
        )
        subject_data_np[subject] = data
        data_list.append(torch.from_numpy(data.reshape(-1, data.shape[2], data.shape[3]).astype(np.float16)))
        if features is None:
            features, text_features = load_target_features(
                config, "train", train_features_path, data.shape[0] // 10
            )
            val_features = load_val_features(
                config, train_features_path, data.shape[0] // 10
            )
            test_features = load_target_features(config, "test", test_features_path, 200)[0]
        test_paths[subject] = (test_path, test_features_path)
        print(f"loaded {subject}: {data.shape}", flush=True)

    n_concepts = subject_data_np[subjects[0]].shape[0] // 10
    split = make_split(
        n_concepts=n_concepts,
        n_val=int(config["protocol"]["n_val_concepts"]),
        seed=seed,
        subject=subjects[0],
        shared=True,
    )
    assert all(
        np.array_equal(
            make_split(
                n_concepts,
                int(config["protocol"]["n_val_concepts"]),
                seed,
                subject,
                shared=True,
            ).val_concepts,
            split.val_concepts,
        )
        for subject in subjects
    )
    print(f"shared val concepts: {len(split.val_concepts)}", flush=True)

    max_joint = int(config["train"].get("max_joint_epochs", 25))
    best_joint = {"top1": -1.0, "top5": -1.0, "epoch": 0}
    joint_history = []
    joint_model = build_model(config).to(device)
    optimizer = torch.optim.AdamW(
        joint_model.parameters(),
        lr=float(config["train"]["lr"]),
        weight_decay=float(config["train"]["weight_decay"]),
    )
    scheduler = make_scheduler(optimizer, config, max_joint)
    loader = make_joint_loader(
        data_list, features, text_features, split.train_concepts, config, seed
    )
    for epoch in range(1, max_joint + 1):
        loss = train_one_epoch(joint_model, loader, optimizer, device, 0, config)
        if scheduler is not None:
            scheduler.step()
        val = evaluate_all(
            joint_model, subject_data_np, val_features, split.val_concepts, device, config
        )
        joint_history.append({"epoch": epoch, "loss": loss, **{k: val[k] for k in ("top1", "top5")}})
        print(
            f"[joint] epoch={epoch} loss={loss:.4f} val_top1={val['top1']:.4f} val_top5={val['top5']:.4f}",
            flush=True,
        )
        if (val["top1"], val["top5"]) > (best_joint["top1"], best_joint["top5"]):
            best_joint = {"top1": val["top1"], "top5": val["top5"], "epoch": epoch}
            torch.save({"model": joint_model.state_dict(), "config": config}, output_dir / "joint_best.pt")
    print(f"best joint epoch: {best_joint}", flush=True)

    # Per-subject fine-tuning from the best joint checkpoint.
    ft_epochs = int(config["train"].get("max_ft_epochs", 15))
    ft_lr = float(config["train"].get("ft_lr", 1e-4))
    ft_patience = int(config["train"].get("ft_patience", 6))
    selection_states = {}
    ft_records = {}
    for subject in subjects:
        data = subject_data_np[subject]
        concepts = split.train_concepts
        dataset = build_image_dataset(
            data,
            features,
            text_features,
            concepts,
            repetition_mode=config["train"].get("repetition_mode", "individual"),
            seed=seed + subject_index(subject),
            channel_dropout=float(config["train"].get("channel_dropout", 0.0)),
            noise_std=float(config["train"].get("noise_std", 0.0)),
        )
        sampler = ImageBatchSampler(
            np.arange(len(dataset)),
            concepts,
            int(config["train"]["batch_size"]),
            "unique_image",
            seed + subject_index(subject),
            repeats=int(config["train"].get("batch_repeats", 4)),
        )
        loader = DataLoader(dataset, batch_sampler=sampler, num_workers=0, pin_memory=torch.cuda.is_available())
        model = build_model(config).to(device)
        model.load_state_dict(torch.load(output_dir / "joint_best.pt", map_location="cpu", weights_only=False)["model"])
        model.to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=ft_lr, weight_decay=float(config["train"]["weight_decay"]))
        scheduler = make_scheduler(optimizer, config, ft_epochs)
        baseline = evaluate_subject(
            model, data, val_features, split.val_concepts, subject_index(subject), config, device
        )
        best = {"epoch": 0, "top1": baseline["top1"], "top5": baseline["top5"], "state": None}
        patience = 0
        for epoch in range(1, ft_epochs + 1):
            loss = train_one_epoch(model, loader, optimizer, device, subject_index(subject), config)
            if scheduler is not None:
                scheduler.step()
            val = evaluate_subject(
                model, data, val_features, split.val_concepts, subject_index(subject), config, device
            )
            print(
                f"[{subject}] FT epoch={epoch} loss={loss:.4f} val_top1={val['top1']:.4f} val_top5={val['top5']:.4f}",
                flush=True,
            )
            if (val["top1"], val["top5"]) > (best["top1"], best["top5"]):
                best = {"epoch": epoch, "top1": val["top1"], "top5": val["top5"], "state": {k: v.cpu() for k, v in model.state_dict().items()}}
                patience = 0
            else:
                patience += 1
            if patience >= ft_patience:
                break
        selection_states[subject] = best
        ft_records[subject] = {"best_ft_epoch": best["epoch"], "val_top1": best["top1"], "val_top5": best["top5"]}
        subject_dir = output_dir / subject / "select"
        subject_dir.mkdir(parents=True, exist_ok=True)
        state = best["state"] if best["state"] is not None else torch.load(output_dir / "joint_best.pt", map_location="cpu")["model"]
        torch.save({"model": state, "config": config, "subject": subject, "epoch": best["epoch"]}, subject_dir / "best.pt")
        save_json(subject_dir / "metrics.json", {"subject": subject, "stage": "select", **ft_records[subject]})
        print(f"[{subject}] selected ft epoch {best['epoch']}", flush=True)

    # Final joint training on all concepts at the selected joint epoch.
    final_joint = train_joint(
        data_list, features, text_features, np.arange(n_concepts),
        config, device, int(best_joint["epoch"]), seed,
    )
    final_records = {}
    for subject in subjects:
        data = subject_data_np[subject]
        concepts = np.arange(data.shape[0] // 10)
        dataset = build_image_dataset(
            data, features, text_features, concepts,
            repetition_mode=config["train"].get("repetition_mode", "individual"),
            seed=seed + subject_index(subject),
            channel_dropout=float(config["train"].get("channel_dropout", 0.0)),
            noise_std=float(config["train"].get("noise_std", 0.0)),
        )
        sampler = ImageBatchSampler(
            np.arange(len(dataset)), concepts, int(config["train"]["batch_size"]),
            "unique_image", seed + subject_index(subject),
            repeats=int(config["train"].get("batch_repeats", 4)),
        )
        loader = DataLoader(dataset, batch_sampler=sampler, num_workers=0, pin_memory=torch.cuda.is_available())
        model = build_model(config).to(device)
        model.load_state_dict(final_joint.state_dict())
        ft_epoch = int(selection_states[subject]["epoch"])
        if ft_epoch > 0:
            optimizer = torch.optim.AdamW(model.parameters(), lr=ft_lr, weight_decay=float(config["train"]["weight_decay"]))
            for epoch in range(1, ft_epoch + 1):
                loss = train_one_epoch(model, loader, optimizer, device, subject_index(subject), config)
                print(f"[{subject}] FINAL FT {epoch}/{ft_epoch} loss={loss:.4f}", flush=True)
        test_path, _ = test_paths[subject]
        test_data, test_times, test_channels = load_eeg(test_path)
        test_data = mask_time_window(test_data, test_times, config.get("time_window"))
        test_data, _ = select_channels(test_data, test_channels, config.get("channels"))
        test_eeg, test_gallery, test_labels = build_test(test_data, test_features)
        with torch.no_grad():
            model.eval()
            emb = []
            for start in range(0, test_eeg.size(0), 256):
                chunk = test_eeg[start : start + 256].to(device)
                ids = torch.full((chunk.size(0),), subject_index(subject), dtype=torch.long, device=device)
                emb.append(model(chunk, ids).float().cpu())
        metrics = retrieval_metrics(torch.cat(emb, 0), test_gallery, test_labels, model.logit_scale.detach().cpu())
        final_records[subject] = {
            "subject": subject,
            "stage": "final",
            "best_ft_epoch": ft_epoch,
            "test": {"n": metrics["n"], "top1": metrics["top1"], "top5": metrics["top5"]},
        }
        final_dir = output_dir / subject / "final"
        final_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"model": model.state_dict(), "config": config, "subject": subject}, final_dir / "model.pt")
        save_json(final_dir / "metrics.json", final_records[subject])
        print(f"[{subject}] TEST top1={metrics['top1']:.4f} top5={metrics['top5']:.4f}", flush=True)

    values1 = [v["test"]["top1"] for v in final_records.values()]
    values5 = [v["test"]["top5"] for v in final_records.values()]
    summary = {
        "run": args.run_id,
        "subjects": len(values1),
        "top1": {"mean": float(np.mean(values1)), "std": float(np.std(values1, ddof=1)) if len(values1) > 1 else 0.0},
        "top5": {"mean": float(np.mean(values5)), "std": float(np.std(values5, ddof=1)) if len(values5) > 1 else 0.0},
        "joint": best_joint,
        "fine_tune": ft_records,
        "per_subject": final_records,
    }
    save_json(output_dir / "summary.json", summary)
    with (output_dir / "summary.csv").open("w", encoding="utf-8") as handle:
        handle.write("subject,top1,top5,best_ft_epoch\n")
        for subject, record in final_records.items():
            handle.write(
                f"{subject},{record['test']['top1']},{record['test']['top5']},{record['best_ft_epoch']}\n"
            )
    print("wrote", output_dir, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
