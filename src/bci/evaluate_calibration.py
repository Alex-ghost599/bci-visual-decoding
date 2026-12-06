"""Validation-selected similarity calibration for frozen ATM-S models.

No model is trained. Calibration is selected on 200 held-out concepts from the
selection-stage checkpoints, then evaluated once on the final test set.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from bci.data import (
    data_paths,
    load_eeg,
    load_features,
    make_split,
    mask_time_window,
    select_channels,
    subject_index,
)
from bci.evaluate_repetitions import build_model, embed, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--baseline-run", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--subjects", default=None)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cuda")
    parser.add_argument("--seed", type=int, default=20261206)
    return parser.parse_args()


def metrics_from_scores(scores: torch.Tensor, labels: torch.Tensor) -> dict:
    order = torch.argsort(scores, dim=1, descending=True)
    ranks = order.eq(labels[:, None]).float().argmax(dim=1) + 1
    return {
        "n": int(ranks.numel()),
        "top1": float((ranks <= 1).float().mean().item()),
        "top5": float((ranks <= 5).float().mean().item()),
    }


def calibrate(q: torch.Tensor, g: torch.Tensor, method: str) -> torch.Tensor:
    if method == "baseline":
        return q @ g.t()
    qn = F.normalize(q, dim=1)
    gn = F.normalize(g, dim=1)
    if method == "l2":
        return qn @ gn.t()
    if method.startswith("csls_cos_"):
        k = int(method.rsplit("_", 1)[1])
        scores = qn @ gn.t()
    elif method.startswith("csls_logit_"):
        k = int(method.rsplit("_", 1)[1])
        scores = q @ g.t()
    else:
        raise ValueError(f"Unknown calibration: {method}")
    qk = torch.topk(scores, k, dim=1).values.mean(dim=1)
    gk = torch.topk(scores, k, dim=0).values.mean(dim=0)
    return 2.0 * scores - qk[:, None] - gk[None, :]


def mean_std(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=1)) if arr.size > 1 else 0.0


def write_markdown(path: Path, summary: dict) -> None:
    lines = [
        "# Similarity calibration",
        "",
        f"Selected method: `{summary['selected_method']}` (validation Top-1, then Top-5).",
        "",
        "## Validation",
        "",
        "| Method | Top-1 | Top-5 |",
        "| --- | ---: | ---: |",
    ]
    for method in summary["methods"]:
        item = summary["validation"][method]
        lines.append(f"| {method} | {item['top1_mean']:.4f} | {item['top5_mean']:.4f} |")
    lines.extend(
        [
            "",
            "## Test",
            "",
            "| Method | Top-1 | Top-5 |",
            "| --- | ---: | ---: |",
        ]
    )
    for method in summary["methods"]:
        item = summary["test"][method]
        lines.append(f"| {method} | {item['top1_mean']:.4f} | {item['top5_mean']:.4f} |")
    lines.extend(
        [
            "",
            "The selected method was chosen before the test pass. Pairing-shuffle",
            "controls are stored in `summary.json`.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = parse_args()
    with open(args.config, encoding="utf-8") as handle:
        config = json.load(handle)
    bci_root = Path(os.environ.get("BCI_ROOT", ""))
    if not bci_root:
        raise SystemExit("BCI_ROOT is not set")
    baseline_run = Path(args.baseline_run)
    if not baseline_run.is_absolute():
        baseline_run = bci_root / "runs" / args.baseline_run
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = bci_root / "runs" / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    subjects = (
        [item.strip() for item in args.subjects.split(",") if item.strip()]
        if args.subjects
        else list(config["subjects"])
    )
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))

    with open(baseline_run / "config.json", encoding="utf-8") as handle:
        baseline_config = json.load(handle)
    with open(baseline_run / "manifest.txt", encoding="utf-8") as handle:
        baseline_manifest = handle.read()
    data_root = bci_root / "data" / baseline_config["data_subdir"]
    train_features, _ = load_features(data_root / "ViT-H-14_features_train.pt")
    test_features, _ = load_features(data_root / "ViT-H-14_features_test.pt")

    methods = ["baseline", "l2"]
    methods += [f"csls_cos_{k}" for k in (1, 5, 10, 20, 50)]
    methods += [f"csls_logit_{k}" for k in (1, 5, 10, 20, 50)]

    rows: list[dict] = []
    shuffle_rows: list[dict] = []
    started = time.time()
    for subject in subjects:
        subject_start = time.time()
        subject_id = subject_index(subject)
        train_path, test_path, _, _ = data_paths(data_root, subject)
        print(f"[{subject}] validation from {train_path}", flush=True)
        train_data, times, ch_names = load_eeg(train_path)
        train_data = mask_time_window(train_data, times, baseline_config.get("time_window"))
        train_data, _ = select_channels(train_data, ch_names, baseline_config.get("channels"))
        split = make_split(
            n_concepts=train_data.shape[0] // 10,
            n_val=int(baseline_config["protocol"]["n_val_concepts"]),
            seed=int(baseline_config["protocol"]["seed"]),
            subject=subject,
        )
        val_concepts = split.val_concepts
        val_rep = torch.from_numpy(
            train_data[val_concepts * 10 + int(baseline_config["protocol"]["val_gallery_image"])].copy()
        ).float()
        val_gallery = train_features[
            val_concepts * 10 + int(baseline_config["protocol"]["val_gallery_image"])
        ]
        labels = torch.arange(len(val_concepts), dtype=torch.long)

        select_model = build_model(baseline_config)
        select_model.load_state_dict(
            torch.load(
                baseline_run / subject / "select" / "best.pt",
                map_location="cpu",
                weights_only=False,
            )["model"]
        )
        select_model.to(device)
        q_val = embed(select_model, val_rep.mean(dim=1), subject_id, device, int(config["batch_size"]))
        for method in methods:
            result = metrics_from_scores(calibrate(q_val, val_gallery, method), labels)
            rows.append({"subject": subject, "split": "validation", "method": method, **result})
        del train_data, val_rep, select_model, q_val

        print(f"[{subject}] final test from {test_path}", flush=True)
        test_data, test_times, test_ch_names = load_eeg(test_path)
        test_data = mask_time_window(test_data, test_times, baseline_config.get("time_window"))
        test_data, _ = select_channels(test_data, test_ch_names, baseline_config.get("channels"))
        test_model = build_model(baseline_config)
        test_model.load_state_dict(
            torch.load(
                baseline_run / subject / "final" / "model.pt",
                map_location="cpu",
                weights_only=False,
            )["model"]
        )
        test_model.to(device)
        q_test = embed(
            test_model,
            torch.from_numpy(test_data.mean(axis=1).copy()),
            subject_id,
            device,
            int(config["batch_size"]),
        )
        test_labels = torch.arange(test_data.shape[0], dtype=torch.long)
        perm = torch.from_numpy(
            np.random.RandomState(args.seed + 7919 + subject_id).permutation(test_data.shape[0])
        )
        for method in methods:
            scores = calibrate(q_test, test_features, method)
            result = metrics_from_scores(scores, test_labels)
            rows.append({"subject": subject, "split": "test", "method": method, **result})
            shuffled = metrics_from_scores(scores[perm], test_labels)
            shuffle_rows.append({"subject": subject, "method": method, **shuffled})
        print(f"[{subject}] done in {time.time() - subject_start:.1f}s", flush=True)
        del test_data, test_model, q_test

    summary: dict = {
        "methods": methods,
        "subjects": subjects,
        "validation": {},
        "test": {},
        "per_subject": {},
        "shuffle_control": shuffle_rows,
        "baseline_run": str(baseline_run),
        "baseline_manifest": baseline_manifest,
        "config": config,
        "elapsed_seconds": time.time() - started,
    }
    for split in ("validation", "test"):
        for method in methods:
            selected = [
                row for row in rows if row["split"] == split and row["method"] == method
            ]
            m1, s1 = mean_std([row["top1"] for row in selected])
            m5, s5 = mean_std([row["top5"] for row in selected])
            summary[split][method] = {
                "top1_mean": m1,
                "top1_std": s1,
                "top5_mean": m5,
                "top5_std": s5,
            }
        summary["per_subject"][split] = {
            subject: {
                method: next(
                    (
                        row
                        for row in rows
                        if row["subject"] == subject
                        and row["split"] == split
                        and row["method"] == method
                    ),
                    None,
                )
                for method in methods
            }
            for subject in subjects
        }
    summary["selected_method"] = max(
        methods,
        key=lambda method: (
            summary["validation"][method]["top1_mean"],
            summary["validation"][method]["top5_mean"],
        ),
    )
    write_json(output_dir / "summary.json", summary)
    write_markdown(output_dir / "summary.md", summary)
    with (output_dir / "per_subject.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["subject", "split", "method", "n", "top1", "top5"]
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"selected={summary['selected_method']}", flush=True)
    print(f"wrote {output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
