"""Three-column calibration evaluation: Inductive Raw / Inductive / Transductive.

All inductive calibration statistics are fitted from validation-side EEG
embeddings only. Transductive methods may use the 200 test queries as a batch and
are explicitly labeled as such.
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
    build_validation_folds,
    data_paths,
    load_eeg,
    load_features,
    make_split,
    mask_time_window,
    select_channels,
    subject_index,
)
from bci.evaluate_repetitions import build_model, embed, write_json
from bci.metrics import retrieval_metrics
from bci.model import ClipLoss, ImageProjector  # noqa: F401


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


def mean_std(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=1)) if arr.size > 1 else 0.0


def inductive_scores(q, g, ref, method, cache):
    if method == "ind_raw":
        return q @ g.t()
    if method == "ind_l2":
        return F.normalize(q, dim=1) @ F.normalize(g, dim=1).t()
    if method == "ind_center":
        return (q - cache["mean"]) @ g.t()
    if method.startswith("ind_zca_"):
        key = method
        if key not in cache:
            lam = float(method.rsplit("_", 1)[1])
            centered = ref - cache["mean"]
            cov = centered.t() @ centered / max(1, centered.size(0) - 1)
            cov = cov + lam * torch.eye(cov.size(0), device=cov.device)
            eigvals, eigvecs = torch.linalg.eigh(cov)
            eigvals = eigvals.clamp_min(1e-6)
            cache[key] = eigvecs @ torch.diag(eigvals.rsqrt()) @ eigvecs.t()
        return (q - cache["mean"]) @ cache[key] @ g.t()
    if method.startswith("ind_csls_l2_"):
        k = int(method.rsplit("_", 1)[1])
        qn = F.normalize(q, dim=1)
        gn = F.normalize(g, dim=1)
        scores = qn @ gn.t()
        gk = torch.topk(F.normalize(ref, dim=1) @ gn.t(), k, dim=0).values.mean(dim=0)
        return scores - gk[None, :]
    if method.startswith("ind_csls_"):
        k = int(method.rsplit("_", 1)[1])
        scores = q @ g.t()
        gk = torch.topk(ref @ g.t(), k, dim=0).values.mean(dim=0)
        return scores - gk[None, :]
    raise ValueError(method)


def transductive_scores(q, g, method):
    if method.startswith("trans_csls_logit_"):
        k = int(method.rsplit("_", 1)[1])
        scores = q @ g.t()
        qk = torch.topk(scores, k, dim=1).values.mean(dim=1)
        gk = torch.topk(scores, k, dim=0).values.mean(dim=0)
        return 2.0 * scores - qk[:, None] - gk[None, :]
    if method.startswith("trans_csls_cos_"):
        k = int(method.rsplit("_", 1)[1])
        scores = F.normalize(q, dim=1) @ F.normalize(g, dim=1).t()
        qk = torch.topk(scores, k, dim=1).values.mean(dim=1)
        gk = torch.topk(scores, k, dim=0).values.mean(dim=0)
        return 2.0 * scores - qk[:, None] - gk[None, :]
    if method.startswith("trans_dual_"):
        parts = method.split("_")
        tau, iters = parts[-2], parts[-1]
        scores = q @ g.t() / float(tau)
        for _ in range(int(iters)):
            scores = scores - torch.logsumexp(scores, dim=1, keepdim=True)
            scores = scores - torch.logsumexp(scores, dim=0, keepdim=True)
        return scores
    raise ValueError(method)


def write_markdown(path: Path, summary: dict) -> None:
    lines = [
        "# Three-column calibration evaluation",
        "",
        f"Run: `{summary['baseline_run']}`",
        "",
        "## Test (200-way)",
        "",
        "| Column | Method | Top-1 | Top-5 |",
        "| --- | --- | ---: | ---: |",
    ]
    for label, key in (
        ("Inductive Raw", "Inductive Raw"),
        ("Inductive Calibrated", "Inductive Calibrated"),
        ("Transductive Calibrated [TRANSDUCTIVE (batch test-time)]", "Transductive Calibrated"),
    ):
        item = summary["test"][key]
        method = ",".join(item.get("methods", []))
        lines.append(f"| {label} | {method} | {item['top1_mean']:.4f} | {item['top5_mean']:.4f} |")
    lines.extend(
        [
            "",
            "## Validation (10-fold exact-image 200-way)",
            "",
            "| Method | Top-1 | Top-5 |",
            "| --- | ---: | ---: |",
        ]
    )
    for method, item in summary["validation"].items():
        lines.append(f"| {method} | {item['top1_mean']:.4f} | {item['top5_mean']:.4f} |")
    lines.extend(
        [
            "",
            "Transductive methods are batch test-time methods and are not",
            "interchangeable with the Inductive columns.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def load_projector(checkpoint: dict, config: dict, device: torch.device):
    state = checkpoint.get("image_projector")
    if state is None:
        return None
    spec = config.get("image_projection", {})
    projector = ImageProjector(
        dim=1024,
        hidden=int(spec.get("hidden", 1024)),
        dropout=float(spec.get("dropout", 0.3)),
    ).to(device)
    projector.load_state_dict(state)
    projector.eval()
    return projector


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
    def load_visual(path: Path):
        if path.exists():
            return torch.load(path, map_location="cpu", weights_only=False)["img_features"].float()
        return load_features(path)[0]

    train_features_path = baseline_config["train"].get("val_image_features")
    test_features_path = baseline_config["train"].get("image_features_test")
    train_features = load_visual(
        (Path(train_features_path) if Path(train_features_path).is_absolute() else Path(os.environ["BCI_ROOT"]) / train_features_path) if train_features_path else data_root / "ViT-H-14_features_train.pt"
    )
    test_features = load_visual(
        (Path(test_features_path) if Path(test_features_path).is_absolute() else Path(os.environ["BCI_ROOT"]) / test_features_path) if test_features_path else data_root / "ViT-H-14_features_test.pt"
    )

    inductive_methods = ["ind_raw", "ind_l2", "ind_center"]
    inductive_methods += [f"ind_zca_{lam}" for lam in (0.001, 0.01, 0.1, 1.0, 10.0)]
    inductive_methods += [f"ind_csls_{k}" for k in (1, 5, 10, 20, 50)]
    inductive_methods += [f"ind_csls_l2_{k}" for k in (1, 5, 10, 20, 50)]
    transductive_methods = [f"trans_csls_logit_{k}" for k in (1, 5, 10, 20, 50)]
    transductive_methods += [f"trans_csls_cos_{k}" for k in (1, 5, 10, 20, 50)]
    transductive_methods += [
        f"trans_dual_{tau}_{iters}"
        for tau in (0.05, 0.1, 0.2, 0.5)
        for iters in (1, 3, 5)
    ]

    rows: list[dict] = []
    shuffle_rows: list[dict] = []
    started = time.time()
    for subject in subjects:
        subject_start = time.time()
        subject_id = subject_index(subject)
        train_path, test_path, _, _ = data_paths(data_root, subject)
        print(f"[{subject}] loading validation data", flush=True)
        train_data, times, ch_names = load_eeg(train_path)
        train_data = mask_time_window(train_data, times, baseline_config.get("time_window"))
        train_data, _ = select_channels(train_data, ch_names, baseline_config.get("channels"))
        split = make_split(
            n_concepts=train_data.shape[0] // 10,
            n_val=int(baseline_config["protocol"]["n_val_concepts"]),
            seed=int(baseline_config["protocol"]["seed"]),
            subject=subject,
            shared=bool(baseline_config["protocol"].get("shared_split", False)),
        )
        select_checkpoint = torch.load(
            baseline_run / subject / "select" / "best.pt",
            map_location="cpu",
            weights_only=False,
        )
        select_model = build_model(baseline_config)
        select_model.load_state_dict(select_checkpoint["model"])
        select_model.to(device)
        select_projector = load_projector(select_checkpoint, baseline_config, device)
        train_features_subject = train_features
        if select_projector is not None:
            with torch.no_grad():
                train_features_subject = select_projector(train_features.to(device)).cpu()
        val_folds = build_validation_folds(
            train_data, train_features_subject, split.val_concepts, n_folds=10
        )
        q_val_folds = [
            embed(select_model, eeg, subject_id, device, int(config["batch_size"]))
            for eeg, _, _ in val_folds
        ]
        for method in inductive_methods:
            vals = []
            for fold_index, (q_fold, gallery, labels) in enumerate(
                ((q, g, l) for q, (_, g, l) in zip(q_val_folds, val_folds))
            ):
                # Strict zero-overlap validation: the reference for fold f
                # contains only the other nine folds.
                ref_val = torch.cat(
                    [q for j, q in enumerate(q_val_folds) if j != fold_index], dim=0
                )
                cache = {"mean": ref_val.mean(dim=0)}
                scores = inductive_scores(q_fold, gallery, ref_val, method, cache)
                vals.append(metrics_from_scores(scores, labels))
            rows.append(
                {
                    "subject": subject,
                    "split": "validation",
                    "column": "inductive",
                    "method": method,
                    "top1": float(np.mean([v["top1"] for v in vals])),
                    "top5": float(np.mean([v["top5"] for v in vals])),
                }
            )
        for method in transductive_methods:
            vals = []
            for q_fold, (_, gallery, labels) in zip(q_val_folds, val_folds):
                vals.append(metrics_from_scores(transductive_scores(q_fold, gallery, method), labels))
            rows.append(
                {
                    "subject": subject,
                    "split": "validation",
                    "column": "transductive",
                    "method": method,
                    "top1": float(np.mean([v["top1"] for v in vals])),
                    "top5": float(np.mean([v["top5"] for v in vals])),
                }
            )
        del train_data, select_model, ref_val, q_val_folds

        print(f"[{subject}] final test", flush=True)
        test_data, test_times, test_ch_names = load_eeg(test_path)
        test_data = mask_time_window(test_data, test_times, baseline_config.get("time_window"))
        test_data, _ = select_channels(test_data, test_ch_names, baseline_config.get("channels"))
        final_checkpoint = torch.load(
            baseline_run / subject / "final" / "model.pt",
            map_location="cpu",
            weights_only=False,
        )
        test_model = build_model(baseline_config)
        test_model.load_state_dict(final_checkpoint["model"])
        test_model.to(device)
        final_projector = load_projector(final_checkpoint, baseline_config, device)
        test_features_subject = test_features
        if final_projector is not None:
            with torch.no_grad():
                test_features_subject = final_projector(test_features.to(device)).cpu()
        q_test = embed(
            test_model,
            torch.from_numpy(test_data.mean(axis=1).copy()),
            subject_id,
            device,
            int(config["batch_size"]),
        )
        # Inductive statistics for the final model come from validation EEG only.
        train_data2, times2, ch2 = load_eeg(train_path)
        train_data2 = mask_time_window(train_data2, times2, baseline_config.get("time_window"))
        train_data2, _ = select_channels(train_data2, ch2, baseline_config.get("channels"))
        train_features_final = train_features
        if final_projector is not None:
            with torch.no_grad():
                train_features_final = final_projector(train_features.to(device)).cpu()
        val_folds2 = build_validation_folds(
            train_data2, train_features_final, split.val_concepts, n_folds=10
        )
        q_val_final = [
            embed(test_model, eeg, subject_id, device, int(config["batch_size"]))
            for eeg, _, _ in val_folds2
        ]
        ref_test = torch.cat(q_val_final, dim=0)
        cache_test = {"mean": ref_test.mean(dim=0)}
        labels = torch.arange(test_data.shape[0], dtype=torch.long)
        perm = torch.from_numpy(
            np.random.RandomState(args.seed + 7919 + subject_id).permutation(test_data.shape[0])
        )
        selected = {}
        for column, methods in (("inductive", inductive_methods), ("transductive", transductive_methods)):
            val_rows = [r for r in rows if r["subject"] == subject and r["column"] == column]
            selected_method = max(val_rows, key=lambda r: (r["top1"], r["top5"]))["method"]
            selected[column] = selected_method
            if column == "inductive":
                test_scores = inductive_scores(q_test, test_features_subject, ref_test, selected_method, cache_test)
                shuffled_scores = inductive_scores(
                    q_test[perm], test_features_subject, ref_test, selected_method, cache_test
                )
            else:
                test_scores = transductive_scores(q_test, test_features_subject, selected_method)
                shuffled_scores = transductive_scores(q_test[perm], test_features_subject, selected_method)
            test_metrics = metrics_from_scores(test_scores, labels)
            shuffle_metrics = metrics_from_scores(shuffled_scores, labels)
            rows.append(
                {
                    "subject": subject,
                    "split": "test",
                    "column": column,
                    "method": selected_method,
                    "top1": test_metrics["top1"],
                    "top5": test_metrics["top5"],
                }
            )
            shuffle_rows.append(
                {
                    "subject": subject,
                    "column": column,
                    "method": selected_method,
                    **shuffle_metrics,
                }
            )
        rows.append(
            {
                "subject": subject,
                "split": "test",
                "column": "raw",
                "method": "inductive_raw",
                "top1": metrics_from_scores(inductive_scores(q_test, test_features_subject, ref_test, "ind_raw", cache_test), labels)["top1"],
                "top5": metrics_from_scores(inductive_scores(q_test, test_features_subject, ref_test, "ind_raw", cache_test), labels)["top5"],
            }
        )
        print(f"[{subject}] done in {time.time() - subject_start:.1f}s", flush=True)
        del test_data, test_model, q_test, train_data2

    summary: dict = {
        "baseline_run": str(baseline_run),
        "baseline_manifest": baseline_manifest,
        "subjects": subjects,
        "config": config,
        "elapsed_seconds": time.time() - started,
        "validation": {},
        "test": {},
        "selected_inductive": {},
        "selected_transductive": {},
        "selected_inductive_raw": "inductive_raw",
        "shuffle_control": shuffle_rows,
        "rows": rows,
    }
    for split in ("validation", "test"):
        split_rows = [r for r in rows if r["split"] == split]
        methods = sorted({r["method"] for r in split_rows})
        for method in methods:
            selected = [r for r in split_rows if r["method"] == method]
            m1, s1 = mean_std([r["top1"] for r in selected])
            m5, s5 = mean_std([r["top5"] for r in selected])
            summary[split][method] = {
                "top1_mean": m1,
                "top1_std": s1,
                "top5_mean": m5,
                "top5_std": s5,
            }
    for column in ("inductive", "transductive"):
        test_rows = [
            r for r in rows if r["split"] == "test" and r["column"] == column
        ]
        m1, s1 = mean_std([r["top1"] for r in test_rows])
        m5, s5 = mean_std([r["top5"] for r in test_rows])
        key = "Inductive Calibrated" if column == "inductive" else "Transductive Calibrated"
        summary["test"][key] = {
            "top1_mean": m1,
            "top1_std": s1,
            "top5_mean": m5,
            "top5_std": s5,
            "methods": sorted({r["method"] for r in test_rows}),
            "n_subjects": len(test_rows),
        }
        summary[f"selected_{column}"] = "per-subject validation-selected"
    raw_test = [r for r in rows if r["split"] == "test" and r["column"] == "raw"]
    m1, s1 = mean_std([r["top1"] for r in raw_test])
    m5, s5 = mean_std([r["top5"] for r in raw_test])
    summary["test"]["Inductive Raw"] = {
        "top1_mean": m1,
        "top1_std": s1,
        "top5_mean": m5,
        "top5_std": s5,
        "methods": ["inductive_raw"],
        "n_subjects": len(raw_test),
    }
    write_json(output_dir / "summary.json", summary)
    write_markdown(output_dir / "summary.md", summary)
    with (output_dir / "per_subject.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["subject", "split", "column", "method", "top1", "top5"]
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
