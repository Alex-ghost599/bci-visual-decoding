"""Evaluate an existing ATM-S baseline at different test repetition counts.

This script does not train or modify any model. It holds the test gallery,
labels, checkpoints, preprocessing, and device fixed, and varies only:
  - the number of test repetitions averaged per query, and
  - the random subset of repetitions used for each draw.

The same nested permutations are used across repetition counts within a
(subject, draw), so the curve is directly comparable.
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

from bci.data import data_paths, load_eeg, load_features, mask_time_window, select_channels, subject_index
from bci.metrics import retrieval_metrics
from bci.model import ATMS, EEGProject


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--baseline-run", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--subjects", default=None, help="Comma-separated override")
    parser.add_argument("--repetitions", default=None, help="Comma-separated override")
    parser.add_argument("--draws", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default=None)
    return parser.parse_args()


def build_model(config: dict):
    m = config["model"]
    if m.get("architecture", "atms") == "eegproject":
        return EEGProject(
            num_channels=m["num_channels"],
            seq_len=m["seq_len"],
            proj_dim=1024,
            variant=m.get("variant", "linear"),
            dropout=m.get("dropout", 0.5),
        )
    return ATMS(
        num_subjects=m["num_subjects"],
        num_channels=m["num_channels"],
        seq_len=m["seq_len"],
        d_model=m["d_model"],
        n_heads=m["n_heads"],
        d_ff=m["d_ff"],
        dropout=m["dropout"],
        layers=m["layers"],
        strip_subject_token=bool(m.get("strip_subject_token", False)),
        subject_adapter=bool(m.get("subject_adapter", False)),
        image_dim=int(m.get("image_dim", 1024)),
    )


@torch.no_grad()
def embed(
    model: ATMS,
    eeg: torch.Tensor,
    subject_id: int,
    device: torch.device,
    batch_size: int,
) -> torch.Tensor:
    model.eval()
    outputs = []
    for start in range(0, eeg.size(0), batch_size):
        chunk = eeg[start : start + batch_size].to(device)
        ids = torch.full((chunk.size(0),), subject_id, dtype=torch.long, device=device)
        outputs.append(model(chunk, ids).float().cpu())
    return torch.cat(outputs, dim=0)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def summarize(rows: list[dict], repetitions: list[int], subjects: list[str]) -> dict:
    per_subject: dict[str, dict[int, dict]] = {}
    for subject in subjects:
        per_subject[subject] = {}
        for r in repetitions:
            selected = [row for row in rows if row["subject"] == subject and row["r"] == r]
            top1 = [row["top1"] for row in selected]
            top5 = [row["top5"] for row in selected]
            per_subject[subject][r] = {
                "draws": len(selected),
                "top1_mean": float(np.mean(top1)),
                "top1_std": float(np.std(top1, ddof=1)) if len(top1) > 1 else 0.0,
                "top5_mean": float(np.mean(top5)),
                "top5_std": float(np.std(top5, ddof=1)) if len(top5) > 1 else 0.0,
            }

    overall = {}
    for r in repetitions:
        subject_top1 = [per_subject[subject][r]["top1_mean"] for subject in subjects]
        subject_top5 = [per_subject[subject][r]["top5_mean"] for subject in subjects]
        overall[r] = {
            "top1_mean": float(np.mean(subject_top1)),
            "top1_std": float(np.std(subject_top1, ddof=1)) if len(subject_top1) > 1 else 0.0,
            "top5_mean": float(np.mean(subject_top5)),
            "top5_std": float(np.std(subject_top5, ddof=1)) if len(subject_top5) > 1 else 0.0,
            "subjects": len(subjects),
        }

    thresholds = {}
    for subject in subjects:
        full_top1 = per_subject[subject][max(repetitions)]["top1_mean"]
        full_top5 = per_subject[subject][max(repetitions)]["top5_mean"]
        thresholds[subject] = {
            "top1_95": next(
                (r for r in repetitions if per_subject[subject][r]["top1_mean"] >= 0.95 * full_top1),
                None,
            ),
            "top5_95": next(
                (r for r in repetitions if per_subject[subject][r]["top5_mean"] >= 0.95 * full_top5),
                None,
            ),
            "full_top1": full_top1,
            "full_top5": full_top5,
        }

    return {
        "repetitions": repetitions,
        "subjects": subjects,
        "per_subject": {
            subject: {str(r): value for r, value in values.items()}
            for subject, values in per_subject.items()
        },
        "overall": {str(r): value for r, value in overall.items()},
        "thresholds": thresholds,
    }


def write_markdown(path: Path, summary: dict) -> None:
    lines = [
        "# Repetition-count evaluation",
        "",
        f"Subjects: {len(summary['subjects'])}. Test gallery: 200 images. No retraining.",
        "",
        "| r | Top-1 mean +/- std | Top-5 mean +/- std |",
        "| ---: | ---: | ---: |",
    ]
    for r in summary["repetitions"]:
        row = summary["overall"][str(r)]
        lines.append(
            f"| {r} | {row['top1_mean']:.4f} +/- {row['top1_std']:.4f} | "
            f"{row['top5_mean']:.4f} +/- {row['top5_std']:.4f} |"
        )
    lines.extend(
        [
            "",
            "The std column is the sample standard deviation across subject means.",
            "",
            "## Repetitions needed to reach 95% of the 80-repetition score",
            "",
            "| Subject | Top-1 threshold | Top-5 threshold |",
            "| --- | ---: | ---: |",
        ]
    )
    for subject in summary["subjects"]:
        item = summary["thresholds"][subject]
        lines.append(
            f"| {subject} | {item['top1_95'] if item['top1_95'] is not None else '>80'} | "
            f"{item['top5_95'] if item['top5_95'] is not None else '>80'} |"
        )
    lines.append("")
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
    repetitions = (
        [int(item) for item in args.repetitions.split(",") if item.strip()]
        if args.repetitions
        else [int(item) for item in config["repetitions"]]
    )
    draws = args.draws if args.draws is not None else int(config["draws"])
    seed = args.seed if args.seed is not None else int(config["seed"])
    device_name = args.device or config.get("device", "auto")
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    repetitions = sorted(dict.fromkeys(repetitions))
    if max(repetitions) > 80 or min(repetitions) < 1:
        raise SystemExit("Repetitions must be in [1, 80]")

    with open(baseline_run / "config.json", encoding="utf-8") as handle:
        baseline_config = json.load(handle)
    with open(baseline_run / "manifest.txt", encoding="utf-8") as handle:
        baseline_manifest = handle.read()
    image_features_test, _ = load_features(
        bci_root / "data" / baseline_config["data_subdir"] / "ViT-H-14_features_test.pt"
    )

    rows: list[dict] = []
    shuffle_rows: list[dict] = []
    started = time.time()
    for subject in subjects:
        subject_start = time.time()
        subject_id = subject_index(subject)
        _, test_path, _, _ = data_paths(
            bci_root / "data" / baseline_config["data_subdir"], subject
        )
        print(f"[{subject}] loading {test_path}", flush=True)
        test_data, test_times, ch_names = load_eeg(test_path)
        test_data = mask_time_window(test_data, test_times, baseline_config.get("time_window"))
        test_data, _ = select_channels(test_data, ch_names, baseline_config.get("channels"))
        if test_data.shape[1] != 80:
            raise ValueError(f"Expected 80 test repetitions for {subject}, got {test_data.shape}")
        checkpoint = torch.load(
            baseline_run / subject / "final" / "model.pt",
            map_location="cpu",
            weights_only=False,
        )
        model = build_model(baseline_config)
        model.load_state_dict(checkpoint["model"])
        model.to(device)

        rng = np.random.RandomState(seed + 1000 * subject_id)
        permutations = [rng.permutation(test_data.shape[1]) for _ in range(draws)]
        for r in repetitions:
            n_draws = 1 if r == 80 else draws
            for draw in range(n_draws):
                indices = permutations[draw][:r]
                eeg = torch.from_numpy(test_data[:, indices].mean(axis=1).copy())
                embeddings = embed(model, eeg, subject_id, device, int(config["batch_size"]))
                metrics = retrieval_metrics(
                    embeddings,
                    image_features_test,
                    torch.arange(test_data.shape[0]),
                    model.logit_scale.detach().cpu(),
                )
                rows.append(
                    {
                        "subject": subject,
                        "r": r,
                        "draw": draw,
                        "n": metrics["n"],
                        "top1": metrics["top1"],
                        "top5": metrics["top5"],
                    }
                )
                print(
                    f"[{subject}] r={r:>2} draw={draw} "
                    f"top1={metrics['top1']:.4f} top5={metrics['top5']:.4f}",
                    flush=True,
                )

        # Pairing control: keep the 80-repetition EEG fixed and break the
        # EEG-to-image correspondence by permuting query rows.
        eeg = torch.from_numpy(test_data.mean(axis=1).copy())
        embeddings = embed(model, eeg, subject_id, device, int(config["batch_size"]))
        perm = torch.from_numpy(np.random.RandomState(seed + 7919 + subject_id).permutation(len(eeg)))
        shuffled = embeddings[perm]
        control = retrieval_metrics(
            shuffled,
            image_features_test,
            torch.arange(test_data.shape[0]),
            model.logit_scale.detach().cpu(),
        )
        shuffle_rows.append(
            {
                "subject": subject,
                "r": 80,
                "top1": control["top1"],
                "top5": control["top5"],
            }
        )
        print(
            f"[{subject}] SHUFFLED r=80 top1={control['top1']:.4f} "
            f"top5={control['top5']:.4f}",
            flush=True,
        )
        print(f"[{subject}] done in {time.time() - subject_start:.1f}s", flush=True)
        del test_data, model, embeddings

    summary = summarize(rows, repetitions, subjects)
    summary["shuffle_control"] = shuffle_rows
    summary["baseline_run"] = str(baseline_run)
    summary["config"] = config
    summary["baseline_manifest"] = baseline_manifest
    summary["elapsed_seconds"] = time.time() - started
    write_json(output_dir / "summary.json", summary)
    write_markdown(output_dir / "summary.md", summary)
    with (output_dir / "per_subject.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["subject", "r", "draw", "n", "top1", "top5"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
