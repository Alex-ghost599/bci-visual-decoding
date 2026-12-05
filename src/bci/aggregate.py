"""Aggregate per-subject baseline results into CSV and Markdown tables."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from bci.metrics import aggregate


def write_outputs(run_dir: Path, summary: dict) -> None:
    csv_path = run_dir / "summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["subject", "top1", "top5", "best_epoch", "train_seconds"],
        )
        writer.writeheader()
        writer.writerows(summary["per_subject"])

    if summary["subjects"] == 0:
        raise SystemExit(f"No final metrics found under {run_dir}")

    lines = [
        "# ATM-S baseline",
        "",
        f"Subjects: {summary['subjects']}",
        "",
        "| Subject | Top-1 | Top-5 | Best epoch | Train seconds |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in summary["per_subject"]:
        lines.append(
            f"| {row['subject']} | {row['top1']:.4f} | {row['top5']:.4f} | "
            f"{row['best_epoch']} | {row['train_seconds']:.1f} |"
        )
    lines.extend(
        [
            "",
            f"Mean Top-1: {summary['top1']['mean']:.4f} +/- {summary['top1']['std']:.4f}",
            f"Mean Top-5: {summary['top5']['mean']:.4f} +/- {summary['top5']['std']:.4f}",
            "",
            "Standard deviation is the sample standard deviation across subjects.",
            "",
        ]
    )
    (run_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    run_dir = Path(args.run_dir)
    summary = aggregate(run_dir)
    write_outputs(run_dir, summary)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
