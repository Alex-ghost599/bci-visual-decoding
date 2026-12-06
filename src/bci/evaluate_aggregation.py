"""Compare waveform, embedding, and logit aggregation on frozen ATM-S models.

This is an exploratory inference-only experiment. It does not train or modify a
model. The final checkpoints were trained on all concepts, so any promising mode
must be re-checked on the selection-stage models and held-out validation
concepts before promotion.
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
from bci.evaluate_repetitions import build_model, embed, write_json
from bci.metrics import retrieval_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--baseline-run", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--subjects", default=None)
    parser.add_argument("--repetitions", default=None)
    parser.add_argument("--draws", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default=None)
    return parser.parse_args()


def metrics_from_logits(logits: torch.Tensor, labels: torch.Tensor) -> dict:
    order = torch.argsort(logits, dim=1, descending=True)
    matches = order.eq(labels[:, None])
    ranks = matches.float().argmax(dim=1) + 1
    return {
        "n": int(ranks.numel()),
        "top1": float((ranks <= 1).float().mean().item()),
        "top5": float((ranks <= 5).float().mean().item()),
    }


def mean_std(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=1)) if arr.size > 1 else 0.0


def write_markdown(path: Path, summary: dict, modes: list[str], repetitions: list[int]) -> None:
    lines = [
        "# Inference aggregation",
        "",
        "Frozen final checkpoints. No training or fine-tuning.",
        "",
    ]
    for mode in modes:
        lines.extend(
            [
                f"## {mode}",
                "",
                "| r | Top-1 mean +/- std | Top-5 mean +/- std |",
                "| ---: | ---: | ---: |",
            ]
        )
        for r in repetitions:
            item = summary["overall"][mode][str(r)]
            lines.append(
                f"| {r} | {item['top1_mean']:.4f} +/- {item['top1_std']:.4f} | "
                f"{item['top5_mean']:.4f} +/- {item['top5_std']:.4f} |"
            )
        lines.append("")
    lines.extend(
        [
            "The std column is the sample standard deviation across subject means.",
            "",
            "This is exploratory: a mode that looks better on test must be checked",
            "on the selection-stage models and held-out validation concepts before",
            "it can be promoted.",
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
    repetitions = (
        [int(item) for item in args.repetitions.split(",") if item.strip()]
        if args.repetitions
        else [int(item) for item in config["repetitions"]]
    )
    repetitions = sorted(dict.fromkeys(repetitions))
    draws = args.draws if args.draws is not None else int(config["draws"])
    seed = args.seed if args.seed is not None else int(config["seed"])
    device_name = args.device or config.get("device", "auto")
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))

    with open(baseline_run / "config.json", encoding="utf-8") as handle:
        baseline_config = json.load(handle)
    with open(baseline_run / "manifest.txt", encoding="utf-8") as handle:
        baseline_manifest = handle.read()
    image_features_test, _ = load_features(
        bci_root / "data" / baseline_config["data_subdir"] / "ViT-H-14_features_test.pt"
    )
    labels = torch.arange(image_features_test.size(0), dtype=torch.long)

    modes = ["waveform", "embedding", "logits"]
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
        checkpoint = torch.load(
            baseline_run / subject / "final" / "model.pt",
            map_location="cpu",
            weights_only=False,
        )
        model = build_model(baseline_config)
        model.load_state_dict(checkpoint["model"])
        model.to(device)
        scale = model.logit_scale.detach().cpu()

        # One forward pass per repetition; reuse embeddings for both
        # embedding-space and logit-space aggregation.
        flat = torch.from_numpy(test_data.reshape(-1, test_data.shape[2], test_data.shape[3]))
        per_rep_emb = embed(model, flat, subject_id, device, int(config["batch_size"]))
        per_rep_emb = per_rep_emb.reshape(test_data.shape[0], test_data.shape[1], -1)
        per_rep_logits = scale * per_rep_emb @ image_features_test.t()

        rng = np.random.RandomState(seed + 1000 * subject_id)
        permutations = [rng.permutation(test_data.shape[1]) for _ in range(draws)]
        for r in repetitions:
            n_draws = 1 if r == 80 else draws
            for draw in range(n_draws):
                indices = permutations[draw][:r]

                waveform = torch.from_numpy(
                    test_data[:, indices].mean(axis=1).copy()
                )
                waveform_emb = embed(model, waveform, subject_id, device, int(config["batch_size"]))
                waveform_metrics = retrieval_metrics(
                    waveform_emb, image_features_test, labels, scale
                )

                embedding_metrics = retrieval_metrics(
                    per_rep_emb[:, indices].mean(dim=1), image_features_test, labels, scale
                )
                logit_metrics = metrics_from_logits(
                    per_rep_logits[:, indices].mean(dim=1), labels
                )

                for mode, result in (
                    ("waveform", waveform_metrics),
                    ("embedding", embedding_metrics),
                    ("logits", logit_metrics),
                ):
                    rows.append(
                        {
                            "subject": subject,
                            "mode": mode,
                            "r": r,
                            "draw": draw,
                            "n": result["n"],
                            "top1": result["top1"],
                            "top5": result["top5"],
                        }
                    )
                print(
                    f"[{subject}] r={r:>2} draw={draw} "
                    f"waveform={waveform_metrics['top1']:.3f}/{waveform_metrics['top5']:.3f} "
                    f"embedding={embedding_metrics['top1']:.3f}/{embedding_metrics['top5']:.3f} "
                    f"logits={logit_metrics['top1']:.3f}/{logit_metrics['top5']:.3f}",
                    flush=True,
                )

        # Pairing control at r=80 for each aggregation mode.
        control_perm = torch.from_numpy(
            np.random.RandomState(seed + 7919 + subject_id).permutation(test_data.shape[0])
        )
        full_waveform_emb = embed(
            model,
            torch.from_numpy(test_data.mean(axis=1).copy()),
            subject_id,
            device,
            int(config["batch_size"]),
        )
        controls = {
            "waveform": retrieval_metrics(
                full_waveform_emb[control_perm], image_features_test, labels, scale
            ),
            "embedding": retrieval_metrics(
                per_rep_emb.mean(dim=1)[control_perm], image_features_test, labels, scale
            ),
            "logits": metrics_from_logits(
                per_rep_logits.mean(dim=1)[control_perm], labels
            ),
        }
        for mode in modes:
            shuffle_rows.append(
                {
                    "subject": subject,
                    "mode": mode,
                    "r": 80,
                    "top1": controls[mode]["top1"],
                    "top5": controls[mode]["top5"],
                }
            )
        print(
            f"[{subject}] SHUFFLED "
            + " ".join(
                f"{mode}={controls[mode]['top1']:.3f}/{controls[mode]['top5']:.3f}"
                for mode in modes
            ),
            flush=True,
        )
        print(f"[{subject}] done in {time.time() - subject_start:.1f}s", flush=True)
        del test_data, model, per_rep_emb, per_rep_logits

    summary: dict = {
        "modes": modes,
        "repetitions": repetitions,
        "subjects": subjects,
        "per_subject": {},
        "overall": {},
        "shuffle_control": shuffle_rows,
        "baseline_run": str(baseline_run),
        "baseline_manifest": baseline_manifest,
        "config": config,
        "elapsed_seconds": time.time() - started,
        "promotion_status": "exploratory; validate on selection-stage models before promotion",
    }
    for mode in modes:
        summary["per_subject"][mode] = {}
        for subject in subjects:
            summary["per_subject"][mode][subject] = {}
            for r in repetitions:
                selected = [
                    row
                    for row in rows
                    if row["subject"] == subject and row["mode"] == mode and row["r"] == r
                ]
                top1 = [row["top1"] for row in selected]
                top5 = [row["top5"] for row in selected]
                m1, s1 = mean_std(top1)
                m5, s5 = mean_std(top5)
                summary["per_subject"][mode][subject][str(r)] = {
                    "draws": len(selected),
                    "top1_mean": m1,
                    "top1_std": s1,
                    "top5_mean": m5,
                    "top5_std": s5,
                }
        summary["overall"][mode] = {}
        for r in repetitions:
            t1 = [summary["per_subject"][mode][s][str(r)]["top1_mean"] for s in subjects]
            t5 = [summary["per_subject"][mode][s][str(r)]["top5_mean"] for s in subjects]
            m1, s1 = mean_std(t1)
            m5, s5 = mean_std(t5)
            summary["overall"][mode][str(r)] = {
                "top1_mean": m1,
                "top1_std": s1,
                "top5_mean": m5,
                "top5_std": s5,
                "subjects": len(subjects),
            }

    write_json(output_dir / "summary.json", summary)
    write_markdown(output_dir / "summary.md", summary, modes, repetitions)
    with (output_dir / "per_subject.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["subject", "mode", "r", "draw", "n", "top1", "top5"]
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
