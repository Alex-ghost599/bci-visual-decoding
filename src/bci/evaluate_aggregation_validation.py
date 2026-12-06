"""Validate inference aggregation on held-out training concepts.

The final checkpoints saw all training concepts, so they cannot validate an
aggregation rule. This script uses the selection-stage checkpoints, which were
trained on 1,454 concepts, and the 200 held-out validation concepts. The only
change is waveform vs embedding aggregation of the four validation repetitions.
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

from bci.data import data_paths, load_eeg, load_features, make_split, subject_index
from bci.evaluate_aggregation import mean_std
from bci.evaluate_repetitions import build_model, embed, write_json
from bci.metrics import retrieval_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--baseline-run", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--subjects", default=None)
    parser.add_argument("--repetitions", default="1,2,4")
    parser.add_argument("--draws", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cpu")
    return parser.parse_args()


def write_markdown(path: Path, summary: dict) -> None:
    lines = [
        "# Inference aggregation: validation check",
        "",
        "Selection-stage checkpoints; 200 held-out training concepts; image 0",
        "is both the gallery item and the query image. No training.",
        "",
        "| Mode | r | Top-1 mean +/- std | Top-5 mean +/- std |",
        "| --- | ---: | ---: | ---: |",
    ]
    for mode in summary["modes"]:
        for r in summary["repetitions"]:
            item = summary["overall"][mode][str(r)]
            lines.append(
                f"| {mode} | {r} | {item['top1_mean']:.4f} +/- {item['top1_std']:.4f} | "
                f"{item['top5_mean']:.4f} +/- {item['top5_std']:.4f} |"
            )
    lines.extend(
        [
            "",
            "The std column is the sample standard deviation across subject means.",
            "",
            "This is validation-side evidence. The test result is only interpreted",
            "after this validation comparison.",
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
    repetitions = sorted({int(item) for item in args.repetitions.split(",") if item.strip()})
    device = torch.device("cpu" if args.device == "auto" else args.device)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))

    with open(baseline_run / "config.json", encoding="utf-8") as handle:
        baseline_config = json.load(handle)
    with open(baseline_run / "manifest.txt", encoding="utf-8") as handle:
        baseline_manifest = handle.read()
    data_root = bci_root / "data" / baseline_config["data_subdir"]
    train_image_features, _ = load_features(data_root / "ViT-H-14_features_train.pt")

    modes = ["waveform", "embedding"]
    rows: list[dict] = []
    shuffle_rows: list[dict] = []
    started = time.time()

    for subject in subjects:
        subject_start = time.time()
        subject_id = subject_index(subject)
        train_path, _, _, _ = data_paths(data_root, subject)
        print(f"[{subject}] loading {train_path}", flush=True)
        data, _, _ = load_eeg(train_path)
        split = make_split(
            n_concepts=data.shape[0] // 10,
            n_val=int(baseline_config["protocol"]["n_val_concepts"]),
            seed=int(baseline_config["protocol"]["seed"]),
            subject=subject,
        )
        val_concepts = split.val_concepts
        # Exact-image validation: image 0 is both query and gallery item.
        per_rep = torch.from_numpy(
            data[val_concepts * 10 + int(baseline_config["protocol"]["val_gallery_image"])].copy()
        ).float()
        gallery = train_image_features[
            val_concepts * 10 + int(baseline_config["protocol"]["val_gallery_image"])
        ]
        labels = torch.arange(len(val_concepts), dtype=torch.long)

        checkpoint = torch.load(
            baseline_run / subject / "select" / "best.pt",
            map_location="cpu",
            weights_only=False,
        )
        model = build_model(baseline_config)
        model.load_state_dict(checkpoint["model"])
        model.to(device)
        scale = model.logit_scale.detach().cpu()

        rng = np.random.RandomState(args.seed + 1000 * subject_id)
        draws = int(args.draws)
        permutations = [rng.permutation(per_rep.shape[1]) for _ in range(draws)]
        for r in repetitions:
            n_draws = 1 if r == per_rep.shape[1] else draws
            for draw in range(n_draws):
                indices = permutations[draw][:r]

                waveform = per_rep[:, indices].mean(dim=1)
                waveform_metrics = retrieval_metrics(
                    embed(model, waveform, subject_id, device, int(config["batch_size"])),
                    gallery,
                    labels,
                    scale,
                )

                flat = per_rep[:, indices].reshape(-1, per_rep.shape[2], per_rep.shape[3])
                per_rep_emb = embed(model, flat, subject_id, device, int(config["batch_size"]))
                per_rep_emb = per_rep_emb.reshape(per_rep.shape[0], -1, per_rep_emb.size(-1))
                embedding_metrics = retrieval_metrics(
                    per_rep_emb.mean(dim=1), gallery, labels, scale
                )

                for mode, result in (
                    ("waveform", waveform_metrics),
                    ("embedding", embedding_metrics),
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
                    f"[{subject}] r={r} draw={draw} "
                    f"waveform={waveform_metrics['top1']:.3f}/{waveform_metrics['top5']:.3f} "
                    f"embedding={embedding_metrics['top1']:.3f}/{embedding_metrics['top5']:.3f}",
                    flush=True,
                )

        full_waveform = per_rep.mean(dim=1)
        full_waveform_emb = embed(
            model, full_waveform, subject_id, device, int(config["batch_size"])
        )
        full_per_rep_emb = embed(
            model,
            per_rep.reshape(-1, per_rep.shape[2], per_rep.shape[3]),
            subject_id,
            device,
            int(config["batch_size"]),
        ).reshape(per_rep.shape[0], per_rep.shape[1], -1)
        control_perm = torch.from_numpy(
            np.random.RandomState(args.seed + 7919 + subject_id).permutation(len(val_concepts))
        )
        controls = {
            "waveform": retrieval_metrics(
                full_waveform_emb[control_perm], gallery, labels, scale
            ),
            "embedding": retrieval_metrics(
                full_per_rep_emb.mean(dim=1)[control_perm], gallery, labels, scale
            ),
        }
        for mode in modes:
            shuffle_rows.append(
                {
                    "subject": subject,
                    "mode": mode,
                    "r": per_rep.shape[1],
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
        del data, per_rep, model, full_waveform_emb, full_per_rep_emb

    summary: dict = {
        "modes": modes,
        "repetitions": repetitions,
        "subjects": subjects,
        "per_subject": {},
        "overall": {},
        "shuffle_control": shuffle_rows,
        "baseline_run": str(baseline_run),
        "baseline_manifest": baseline_manifest,
        "elapsed_seconds": time.time() - started,
        "validation_concepts": "200 held-out training concepts; image 0 exact-image query",
        "promotion_status": "validation-side evidence; compare with E1 test result",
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
                m1, s1 = mean_std([row["top1"] for row in selected])
                m5, s5 = mean_std([row["top5"] for row in selected])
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
    write_markdown(output_dir / "summary.md", summary)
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
