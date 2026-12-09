"""Create volume-grid diagnostic worktrees (users k x per-user image fraction f) and queue them.

Each run trains the baseline recipe (51f8048) on the first k training users, each contributing an
independent random subset of round(f * N) images (all viewings), so total volume = k * f user-worths.
    python3 scripts/ar_volume_grid.py            # creates missing worktrees, appends to queue.txt
"""
import subprocess, sys
from fractions import Fraction as Fr
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
WT = Path("/workspace/projects/bci-wt")
QUEUE = Path("/workspace/data/bci/autoresearch/queue.txt")
BASE = "51f8048"
GRID = [  # (users, per-user fraction, partition seed)
    (7, Fr(1, 49), 0), (7, Fr(1, 14), 0), (7, Fr(2, 7), 0), (7, Fr(4, 7), 0),
    (3, Fr(1, 21), 0), (3, Fr(1, 6), 0), (3, Fr(1, 3), 0), (3, Fr(2, 3), 0), (3, Fr(1), 0),
    (1, Fr(1, 2), 0),
    (1, Fr(1, 2), 1), (1, Fr(1, 7), 1), (3, Fr(1, 21), 1), (3, Fr(1, 6), 1), (3, Fr(1, 3), 1),
    (7, Fr(1, 49), 1), (7, Fr(1, 14), 1),
]


def patch(src: str, k: int, f: Fr, seed: int) -> str:
    old_load = """    eeg = torch.stack([ctx.eeg[s] for s in ctx.subjects]).to(dev)  # (S, N, R, C, T) f16
    S, N = eeg.shape[:2]
"""
    new_load = f"""    eeg = torch.stack([ctx.eeg[s] for s in ctx.subjects[:{k}]]).to(dev)  # (S, N, R, C, T) f16
    S, N = eeg.shape[:2]
    # volume grid: each user contributes an independent random {f} of the images (all viewings)
    n_keep = max(1, round(N * {f.numerator} / {f.denominator}))
    part = torch.stack([torch.from_numpy(np.random.RandomState({seed} * 100 + s).permutation(N)[:n_keep])
                        for s in range(S)]).to(dev)  # (S, n_keep)
"""
    old_rows = """        rows = torch.from_numpy(rng.randint(0, N, c["batch"])).to(dev)
        subj = torch.from_numpy(rng.randint(0, S, c["batch"])).to(dev)
"""
    new_rows = """        subj = torch.from_numpy(rng.randint(0, S, c["batch"])).to(dev)
        rows = part[subj, torch.from_numpy(rng.randint(0, part.size(1), c["batch"])).to(dev)]
"""
    assert src.count(old_load) == 1 and src.count(old_rows) == 1
    return src.replace(old_load, new_load).replace(old_rows, new_rows)


def main():
    queued = QUEUE.read_text() if QUEUE.exists() else ""
    for k, f, seed in GRID:
        name = f"G-k{k}-f{f.numerator}o{f.denominator}-s{seed}"
        wt = WT / name
        if not wt.exists():
            subprocess.run(["git", "-C", str(REPO), "worktree", "add", "-q", str(wt), "-b", f"ar/{name}", BASE], check=True)
            subprocess.run(["git", "config", "--global", "--add", "safe.directory", str(wt)], check=True)
            p = wt / "src/bci/research/method.py"
            p.write_text(patch(p.read_text(), k, f, seed))
            subprocess.run(["git", "-C", str(wt), "commit", "-qam",
                            f"diagnostic: volume grid {k} users x {f} of images each (seed {seed})"], check=True)
        if f" {name}\n" not in queued and not queued.endswith(f" {name}"):
            with QUEUE.open("a") as q:
                q.write(f"{wt} {name}\n")
            print("queued", name, "volume =", k * f, "user-worths")


if __name__ == "__main__":
    sys.exit(main())
