"""Screen image feature sets by held-out ridge encoding r of the 7-user grand-average response (EEG2 train users,
40 ms bins, 10% held-out images). python scripts/screen_features.py <name> [<name> ...]  (names in features dir;
'clip' = ViT-H-14 final; 'a+b' = concatenation)."""
import sys
import numpy as np, torch
from pathlib import Path
from bci.adapt.data import load_features
F_ = '/workspace/data/bci/things-eeg2-atm/features'
z = lambda a: (a - a.mean(0)) / (a.std(0) + 1e-8)
clip = z(load_features(Path('/workspace/data/bci/things-eeg2-atm/compact')).train_img.double())
get = lambda n: clip if n == 'clip' else torch.load(f'{F_}/{n}_train.pt').double()
E = '/workspace/data/bci/things-eeg2-atm/compact'
Y = sum(torch.from_numpy(np.asarray(np.load(f'{E}/sub-0{i}/eeg_training_f16.npy', mmap_mode='r'), dtype=np.float32)).mean(1) for i in range(1, 8)) / 7
Y = Y.unflatten(2, (25, 10)).mean(3).flatten(1).double().cuda()
perm = np.random.RandomState(0).permutation(len(Y)); tr, te = torch.from_numpy(perm[:14886]).cuda(), torch.from_numpy(perm[14886:]).cuda()
Y = Y - Y[tr].mean(0)
for name in sys.argv[1:]:
    X = torch.cat([get(n) for n in name.split('+')], 1).cuda(); X = X - X[tr].mean(0)
    G, B = X[tr].t() @ X[tr], X[tr].t() @ Y[tr]; best = None
    for lam in (1e2, 1e3, 3e3, 1e4, 3e4, 1e5, 3e5, 1e6):
        P = X[te] @ torch.linalg.solve(G + lam * torch.eye(X.size(1), device='cuda', dtype=X.dtype), B)
        r = torch.nn.functional.cosine_similarity(P - P.mean(0), Y[te] - Y[te].mean(0), dim=0)
        if best is None or r.mean() > best[0].mean(): best = (r, lam)
    rt = best[0].view(63, 25).mean(0).cpu().numpy()
    print(f"{name:40s} r {best[0].mean().item():.4f}  early(80-160) {rt[2:4].mean():.3f}  late(200-400) {rt[5:10].mean():.3f}  lam {best[1]:g}", flush=True)
