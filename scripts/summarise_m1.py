"""Summarise M1 fold JSONs into a markdown table (means over folds, wins vs no adaptation)."""

import json
import sys
from pathlib import Path

import numpy as np

run_dir = Path(sys.argv[1])
folds = sorted(run_dir.glob("fold-*.json"))
rows: dict[tuple, list] = {}
base: dict[str, dict] = {}
for f in folds:
    d = json.loads(f.read_text())
    for r in d["runs"]:
        t0, t1 = r["trajectory"][0], r["trajectory"][-1]
        if r["condition"] == "recon":
            base[f.stem] = t0  # step 0 of a zero-initialised adapter = no adaptation
        rows.setdefault((r["condition"], r["lr"]), []).append((f.stem, r, t1))

keys = ["val_single_top1", "val_single_csls_top1", "val_avg_top1", "test_single_top1_descriptive",
        "test_avg_top1_descriptive"]
print(f"{len(folds)} folds\n")
print("| condition | lr | rho0 | beta | val single | single+CSLS | val avg (4) | wins single | test single | test avg (80) |")
print("|---|---|---|---|---|---|---|---|---|---|")
ref = [base[k] for k in sorted(base)]
print("| none | - | - | - | " + " | ".join(f"{100*np.mean([b[k] for b in ref]):.2f}" for k in keys[:3])
      + " | - | " + " | ".join(f"{100*np.mean([b[k] for b in ref]):.2f}" for k in keys[3:]) + " |")
for (cond, lr), items in rows.items():
    rho = np.nanmean([r["trajectory"][0].get("rho", np.nan) for _, r, _ in items])
    beta = np.nanmean([r["beta"] for _, r, _ in items])
    vals = {k: np.mean([t[k] for _, _, t in items]) for k in keys}
    wins = sum(t["val_single_top1"] > base[s]["val_single_top1"] for s, _, t in items)
    print(f"| {cond} | {lr} | {rho:.2f} | {beta:.2f} | {100*vals[keys[0]]:.2f} | {100*vals[keys[1]]:.2f} | "
          f"{100*vals[keys[2]]:.2f} | {wins}/{len(items)} | {100*vals[keys[3]]:.2f} | {100*vals[keys[4]]:.2f} |")
