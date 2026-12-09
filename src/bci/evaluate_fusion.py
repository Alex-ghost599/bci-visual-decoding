"""Validation-only CORTIVA-style candidate-score fusion."""

from __future__ import annotations

import argparse
import itertools
import json
import os
from pathlib import Path

import numpy as np
import torch

from bci.data import (
    build_test,
    build_validation_folds,
    data_paths,
    load_eeg,
    load_features,
    mask_time_window,
    select_channels,
    subject_index,
)
from bci.evaluate_repetitions import build_model
from bci.metrics import retrieval_metrics
from bci.train import load_val_features, resolve_feature_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", required=True, help="comma-separated teacher configs")
    parser.add_argument("--runs", required=True, help="comma-separated run directories")
    parser.add_argument("--subject", default=None)
    parser.add_argument("--subjects", default=None)
    parser.add_argument("--output", required=True)
    parser.add_argument("--weights-step", type=float, default=0.1)
    parser.add_argument("--csls-k", type=int, default=50)
    parser.add_argument("--calibration", choices=["raw", "csls", "transductive"], default="csls")
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def score_metrics(scores: torch.Tensor, labels: torch.Tensor) -> dict:
    order = torch.argsort(scores, dim=1, descending=True)
    ranks = order.eq(labels[:, None]).float().argmax(dim=1) + 1
    return {"top1": float((ranks <= 1).float().mean()), "top5": float((ranks <= 5).float().mean())}


def score_zscore(scores: torch.Tensor) -> torch.Tensor:
    """Standardize each query row, never the full query-by-gallery matrix."""
    mean = scores.mean(dim=1, keepdim=True)
    std = scores.std(dim=1, keepdim=True).clamp_min(1e-6)
    return (scores - mean) / std


def shuffle_query_scores(
    test_scores: list[torch.Tensor], seed: int = 20261205
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Shuffle query rows before any calibration; return scores and permutation."""
    n = test_scores[0].size(0)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    return [scores[perm] for scores in test_scores], perm


def topk_mean(scores: torch.Tensor, k: int, dim: int) -> torch.Tensor:
    k = min(int(k), scores.size(dim))
    return torch.topk(scores, k, dim=dim).values.mean(dim=dim)


def csls(
    scores: torch.Tensor,
    reference: torch.Tensor,
    k: int,
    gallery_hubness: torch.Tensor | None = None,
) -> torch.Tensor:
    """Inductive CSLS with gallery hubness from reference EEG embeddings.

    ``gallery_hubness`` must be computed as top-k means of
    ``reference_embeddings @ test_gallery.T``.  Falling back to ``reference``
    scores is only valid when the reference and query galleries are identical.
    """
    qk = topk_mean(scores, k, dim=1)[:, None]
    gk = (
        gallery_hubness[None, :]
        if gallery_hubness is not None
        else topk_mean(reference, k, dim=0)[None, :]
    )
    return 2.0 * scores - qk - gk


def dual_softmax(scores: torch.Tensor, tau: float = 0.1, iters: int = 5) -> torch.Tensor:
    logits = scores / max(tau, 1e-6)
    for _ in range(iters):
        logits = logits - torch.logsumexp(logits, dim=1, keepdim=True)
        logits = logits - torch.logsumexp(logits, dim=0, keepdim=True)
    return logits


def simplex_weights(n: int, step: float) -> list[tuple[float, ...]]:
    units = int(round(1.0 / step))
    rows = []
    for cuts in itertools.combinations(range(units + n - 1), n - 1):
        prev = -1
        counts = []
        for cut in cuts + (units + n - 1,):
            counts.append(cut - prev - 1)
            prev = cut
        rows.append(tuple(count / units for count in counts))
    return rows


def load_teacher(config_path: Path, run: Path, subject: str, device: torch.device):
    config = json.loads(config_path.read_text())
    data_root = Path(os.environ["BCI_ROOT"]) / "data" / config["data_subdir"]
    _, test_path, train_features_path, test_features_path = data_paths(data_root, subject)
    val_features = load_val_features(config, train_features_path, 1654).float()
    test_features = load_features(test_features_path)[0].float()
    custom_test = config["train"].get("image_features_test")
    if custom_test:
        test_features = torch.load(resolve_feature_path(custom_test), map_location="cpu", weights_only=False)[
            "img_features"
        ].float()
    data, times, channels = load_eeg(data_paths(data_root, subject)[0])
    data = mask_time_window(data, times, config.get("time_window"))
    data, _ = select_channels(data, channels, config.get("channels"))
    split_seed = int(config["protocol"]["seed"])
    from bci.data import make_split

    split = make_split(
        data.shape[0] // 10,
        int(config["protocol"]["n_val_concepts"]),
        split_seed,
        subject,
        shared=bool(config["protocol"].get("shared_split", False)),
    )
    folds = build_validation_folds(
        data, val_features, split.val_concepts, n_folds=int(config["protocol"].get("validation_folds", 10))
    )
    model = build_model(config).to(device)
    checkpoint = torch.load(run / subject / "select" / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    val_scores = []
    val_embeddings = []
    with torch.no_grad():
        for eeg, gallery, _ in folds:
            ids = torch.full((eeg.size(0),), subject_index(subject), dtype=torch.long, device=device)
            emb = model(eeg.float().to(device), ids).float().cpu()
            val_embeddings.append(emb)
            val_scores.append(emb @ gallery.float().t())
    val_hubness = []
    for fold_index, (_, gallery, _) in enumerate(folds):
        reference = torch.cat(
            [x for j, x in enumerate(val_embeddings) if j != fold_index], 0
        )
        val_hubness.append(topk_mean(reference @ gallery.float().t(), 50, dim=0))
    test_data, test_times, test_channels = load_eeg(test_path)
    test_data = mask_time_window(test_data, test_times, config.get("time_window"))
    test_data, _ = select_channels(test_data, test_channels, config.get("channels"))
    eeg, gallery, labels = build_test(test_data, test_features)
    final_model = build_model(config).to(device)
    final_checkpoint = torch.load(run / subject / "final" / "model.pt", map_location="cpu", weights_only=False)
    final_model.load_state_dict(final_checkpoint["model"])
    final_model.eval()
    with torch.no_grad():
        emb = final_model(eeg.float().to(device), torch.full((eeg.size(0),), subject_index(subject), dtype=torch.long, device=device))
        test_embeddings = emb.float().cpu()
        test_scores = test_embeddings @ gallery.float().t()
    all_val_embeddings = torch.cat(val_embeddings, 0)
    test_hubness = topk_mean(all_val_embeddings @ gallery.float().t(), 50, dim=0)
    return val_scores, val_hubness, test_scores, test_hubness, labels, split


def evaluate_weights(
    val_scores,
    val_hubness,
    test_scores,
    test_hubness,
    labels,
    weights,
    csls_k,
    calibration="csls",
):
    val_fused = []
    for fold_index in range(len(val_scores[0])):
        if calibration in {"raw", "transductive"}:
            fused = sum(w * score_zscore(teacher_folds[fold_index]) for w, teacher_folds in zip(weights, val_scores))
        else:
            fused = sum(
                w * score_zscore(
                    csls(
                        teacher_folds[fold_index],
                        torch.empty(0),
                        csls_k,
                        gallery_hubness=teacher_hubness[fold_index],
                    )
                )
                for w, teacher_folds, teacher_hubness in zip(weights, val_scores, val_hubness)
            )
        if calibration == "transductive":
            fused = dual_softmax(fused)
        val_fused.append(fused)
    val_metrics = [score_metrics(s, labels) for s in val_fused]
    if calibration in {"raw", "transductive"}:
        test_fused = sum(w * score_zscore(teacher_test) for w, teacher_test in zip(weights, test_scores))
    else:
        test_fused = sum(
            w * score_zscore(
                csls(teacher_test, torch.empty(0), csls_k, gallery_hubness=teacher_hubness)
            )
            for w, teacher_test, teacher_hubness in zip(weights, test_scores, test_hubness)
        )
    if calibration == "transductive":
        test_fused = dual_softmax(test_fused)
    test_metrics = score_metrics(test_fused, labels)
    return (
        float(np.mean([m["top1"] for m in val_metrics])),
        float(np.mean([m["top5"] for m in val_metrics])),
        float(test_metrics["top1"]),
        float(test_metrics["top5"]),
        test_fused,
    )


def main() -> int:
    args = parse_args()
    configs = [Path(item.strip()) for item in args.configs.split(",")]
    runs = [Path(item.strip()) for item in args.runs.split(",")]
    if len(configs) != len(runs):
        raise ValueError("configs and runs must have equal length")
    if args.subjects:
        subjects = [item.strip() for item in args.subjects.split(",") if item.strip()]
    elif args.subject:
        subjects = [args.subject]
    else:
        raise ValueError("provide --subject or --subjects")
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    per_subject = {}
    teacher_meta = None
    for subject in subjects:
        teachers = []
        labels = None
        for config, run in zip(configs, runs):
            val_scores, val_hubness, test_scores, test_hubness, labels, _ = load_teacher(
                config, run, subject, device
            )
            teachers.append(
                {
                    "config": str(config),
                    "run": str(run),
                    "val": val_scores,
                    "val_hubness": val_hubness,
                    "test": test_scores,
                    "test_hubness": test_hubness,
                }
            )
        per_subject[subject] = {"teachers": teachers, "labels": labels}
        if teacher_meta is None:
            teacher_meta = [{"config": t["config"], "run": t["run"]} for t in teachers]
        print(f"loaded {subject}", flush=True)
    grids = simplex_weights(len(configs), args.weights_step)
    best = None
    ablations = []
    for weights in grids:
        values = []
        for subject in subjects:
            entry = per_subject[subject]
            values.append(
                evaluate_weights(
                    [t["val"] for t in entry["teachers"]],
                    [t["val_hubness"] for t in entry["teachers"]],
                    [t["test"] for t in entry["teachers"]],
                    [t["test_hubness"] for t in entry["teachers"]],
                    entry["labels"],
                    weights,
                    args.csls_k,
                    args.calibration,
                )
            )
        row = {
            "weights": list(weights),
            "val_top1": float(np.mean([v[0] for v in values])),
            "val_top5": float(np.mean([v[1] for v in values])),
            "test_top1": float(np.mean([v[2] for v in values])),
            "test_top5": float(np.mean([v[3] for v in values])),
        }
        ablations.append(row)
        if best is None or (row["val_top1"], row["val_top5"]) > (best["val_top1"], best["val_top5"]):
            best = row
    # Recompute the selected fusion per subject for shuffle/per-subject output.
    subject_rows = {}
    all_shuffle = []
    for subject in subjects:
        entry = per_subject[subject]
        shuffled_tests, _ = shuffle_query_scores(
            [t["test"] for t in entry["teachers"]],
            seed=20261205,
        )
        # Shuffle query rows before any calibration, then apply the same fusion.
        shuffled_values = evaluate_weights(
            [t["val"] for t in entry["teachers"]],
            [t["val_hubness"] for t in entry["teachers"]],
            shuffled_tests,
            [t["test_hubness"] for t in entry["teachers"]],
            entry["labels"],
            best["weights"],
            args.csls_k,
            args.calibration,
        )
        shuffled = score_metrics(shuffled_values[4], entry["labels"])
        values = evaluate_weights(
            [t["val"] for t in entry["teachers"]],
            [t["val_hubness"] for t in entry["teachers"]],
            [t["test"] for t in entry["teachers"]],
            [t["test_hubness"] for t in entry["teachers"]],
            entry["labels"],
            best["weights"],
            args.csls_k,
            args.calibration,
        )
        fused = values[4]
        subject_rows[subject] = {
            "val_top1": values[0],
            "val_top5": values[1],
            "test_top1": values[2],
            "test_top5": values[3],
        }
        all_shuffle.append(shuffled)
    output = {
        "subjects": subjects,
        "teachers": teacher_meta,
        "calibration": args.calibration,
        "best": best,
        "shuffle": {
            "top1": float(np.mean([x["top1"] for x in all_shuffle])),
            "top5": float(np.mean([x["top5"] for x in all_shuffle])),
        },
        "per_subject": subject_rows,
        "ablations": ablations,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"best": best, "shuffle": output["shuffle"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
