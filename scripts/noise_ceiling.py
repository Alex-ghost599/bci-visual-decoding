"""Single-trial noise ceiling (descriptive, test set): 200-way template matching where each image's template is
the mean of its OTHER test repeats (leave-one-out), in the subject's noise-whitened space (Kronecker space x time,
from residuals). Upper reference for any single-trial decoder of that subject; not a benchmark number.

python scripts/noise_ceiling.py <compact root> sub-01 [sub-02 ...] [--bin 5] [--t1 250] [--chans alljoined]
"""
import argparse, json
import numpy as np, torch

ap = argparse.ArgumentParser()
ap.add_argument("root"); ap.add_argument("subs", nargs="+")
ap.add_argument("--bin", type=int, default=5); ap.add_argument("--t1", type=int, default=250)
ap.add_argument("--shrink", type=float, default=0.1); ap.add_argument("--chans", default=None)
a = ap.parse_args()
dev = torch.device("cuda")


def inv_sqrt(S, s):
    S = (1 - s) * S + s * S.diagonal().mean() * torch.eye(S.size(0), device=S.device, dtype=S.dtype)
    e, V = torch.linalg.eigh(S)
    return V @ torch.diag(e.clamp_min(1e-10) ** -0.5) @ V.t()


sel = None
if a.chans == "alljoined":
    from bci.raw.preprocess import RELEASE_CHANNELS
    aj = "Cz FCz AFz Fp1 F5 F1 CP5 CP3 CP1 P1 P3 P5 P7 PO7 PO3 O1 Pz POz Oz O2 PO4 PO8 P8 P6 P4 P2 CP2 CP4 CP6 F2 F6 Fp2".split()
    sel = [list(RELEASE_CHANNELS).index(c) for c in aj]
for sub in a.subs:
    x = torch.from_numpy(np.asarray(np.load(f"{a.root}/{sub}/eeg_test_f16.npy", mmap_mode="r"), dtype=np.float32))
    if sel is not None:
        x = x[:, :, sel]
    x = x[..., : a.t1 // a.bin * a.bin].unflatten(-1, (-1, a.bin)).mean(-1).to(dev).double()  # (I, R, C, Tb)
    I, R, C, Tb = x.shape
    m = x.mean(1, keepdim=True)
    res = x - m
    Sc = torch.einsum("irct,irdt->cd", res, res) / (I * R * Tb)
    Wc = inv_sqrt(Sc, a.shrink)
    rc = torch.einsum("cd,irdt->irct", Wc, res)
    St = torch.einsum("irct,ircs->ts", rc, rc) / (I * R * C)
    Wt = inv_sqrt(St, a.shrink)
    wx = torch.einsum("cd,irdt,st->ircs", Wc, x, Wt).flatten(2)  # whitened trials (I, R, C*Tb)
    tot = wx.sum(1)  # (I, D)
    full = tot / R
    hits = []
    for r in range(R):
        q = wx[:, r]  # (I, D)
        loo = (tot - q) / (R - 1)
        T = full.unsqueeze(0).expand(I, I, -1).clone()
        T[torch.arange(I), torch.arange(I)] = loo
        d = ((q[:, None, :] - T) ** 2).sum(-1)
        hits.append((d.argmin(1) == torch.arange(I, device=dev)).double().mean().item())
    print(json.dumps({"subject": sub, "reps": R, "chans": C, "bins": Tb, "ceiling_top1": round(100 * float(np.mean(hits)), 2)}), flush=True)
