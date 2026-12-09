"""Failure analysis for the final J1 retrieval model."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from bci.data import build_test, data_paths, load_eeg, load_features, mask_time_window, select_channels, subject_index
from bci.evaluate_repetitions import build_model
from bci.train import resolve_feature_path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    root = Path(os.environ["BCI_ROOT"])
    config = json.loads(Path(args.config).read_text())
    run = Path(args.run)
    if not run.is_absolute():
        run = root / "runs" / run
    custom_test = config["train"].get("image_features_test")
    test_features_path = (
        resolve_feature_path(custom_test)
        if custom_test
        else root / "data" / config["data_subdir"] / "ViT-H-14_features_test.pt"
    )
    test_features = torch.load(test_features_path, map_location="cpu", weights_only=False)["img_features"].float()
    metadata = np.load(
        root / "data" / config["data_subdir"] / "images" / "image_metadata.npy", allow_pickle=True
    ).item()
    names = metadata["test_img_concepts"]
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    records = []
    for subject_dir in sorted(run.glob("sub-*")):
        subject = subject_dir.name
        model = build_model(config).to(device)
        state = torch.load(subject_dir / "final" / "model.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        model.eval()
        _, test_path, _, _ = data_paths(root / "data" / config["data_subdir"], subject)
        test_data, times, channels = load_eeg(test_path)
        test_data = mask_time_window(test_data, times, config.get("time_window"))
        test_data, _ = select_channels(test_data, channels, config.get("channels"))
        eeg, gallery, labels = build_test(test_data, test_features)
        with torch.no_grad():
            emb = model(eeg.to(device), torch.full((eeg.size(0),), subject_index(subject), dtype=torch.long, device=device))
        scores = emb.float().cpu() @ gallery.t()
        ranks = torch.argsort(scores, dim=1, descending=True).eq(labels[:, None]).float().argmax(1) + 1
        predicted = scores.argmax(1).tolist()
        for index, rank in enumerate(ranks.tolist()):
            records.append(
                {
                    "subject": subject,
                    "concept": names[index],
                    "predicted": names[int(predicted[index])],
                    "rank": int(rank),
                    "top1": bool(rank == 1),
                    "top5": bool(rank <= 5),
                }
            )
    summary = {
        "n": len(records),
        "top1": float(np.mean([r["top1"] for r in records])),
        "top5": float(np.mean([r["top5"] for r in records])),
        "rank_counts": {str(k): int(sum(r["rank"] == k for r in records)) for k in range(1, 11)},
        "failures": [r for r in records if not r["top5"]],
        "near_misses": [r for r in records if 1 < r["rank"] <= 5],
        "worst_concepts": sorted(
            {
                concept: sum(1 for r in records if r["concept"] == concept and not r["top5"])
                for concept in {r["concept"] for r in records}
            }.items(),
            key=lambda item: item[1],
            reverse=True,
        )[:20],
    }
    Path(args.output).write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"n": summary["n"], "top1": summary["top1"], "top5": summary["top5"], "failures": len(summary["failures"])}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
