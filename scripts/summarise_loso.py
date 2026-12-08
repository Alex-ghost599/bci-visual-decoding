"""Paired LOSO comparison of two recipes: python scripts/summarise_loso.py <dir> <tagA> <tagB>."""
import json, sys
from pathlib import Path
import numpy as np

d, A, B = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
subs = [f"sub-{i:02d}" for i in range(1, 11)]
rows = []
for s in subs:
    a, b = d / f"loso-{A}-{s}.json", d / f"loso-{B}-{s}.json"
    if a.exists() and b.exists():
        rows.append((s, json.loads(a.read_text()), json.loads(b.read_text())))
print(f"{len(rows)} paired folds\n")
metrics = [("val_single_top1", "val single Top-1"), ("val_single_top5", "val single Top-5"),
           ("test_single_top1_descriptive", "test single Top-1 (descr.)"),
           ("test_avg80_top1_descriptive", "test 80-avg Top-1 (descr.)")]
print(f"| track | metric | {A} | {B} | diff | folds {B} > {A} |")
print("|---|---|---|---|---|---|")
for track in ("zero", "cal300"):
    for key, name in metrics:
        xa = np.array([r[1][track][key] for r in rows]); xb = np.array([r[2][track][key] for r in rows])
        diff = xb - xa
        se = diff.std(ddof=1) / np.sqrt(len(diff)) if len(diff) > 1 else float("nan")
        print(f"| {track} | {name} | {xa.mean():.2f} | {xb.mean():.2f} | {diff.mean():+.2f} +- {se:.2f} | {(diff > 0).sum()}/{len(diff)} |")
print("\nper fold (val single Top-1, zero / cal300):")
for s, a, b in rows:
    print(f"  {s}: {A} {a['zero']['val_single_top1']:.2f} / {a['cal300']['val_single_top1']:.2f}   "
          f"{B} {b['zero']['val_single_top1']:.2f} / {b['cal300']['val_single_top1']:.2f}")
