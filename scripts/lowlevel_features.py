"""Hand-crafted low-level image features for THINGS-EEG2 (rows in the ATM feature order: sorted concepts,
sorted files): opponent-colour 8x8 thumbnail (192), Gabor energy 4 scales x 4 orientations on a 4x4 grid (256),
global luminance / contrast / colourfulness (6). Writes <out>/lowlevel_{train,test}.pt, float32, z-scored per dim
with train statistics.

python scripts/lowlevel_features.py <images_set dir> <out dir>
"""
import math, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
from PIL import Image

src, out = Path(sys.argv[1]), Path(sys.argv[2])
dev = torch.device("cuda")
S = 128


def load(p):
    im = Image.open(p).convert("RGB").resize((S, S), Image.BILINEAR)
    return np.asarray(im, dtype=np.uint8)


def gabor_bank():
    ks = []
    for f in (0.25, 0.125, 0.0625, 0.03125):  # cycles per pixel at 128 px
        sig = 0.56 / f
        n = int(min(63, 2 * math.ceil(2.5 * sig) + 1))
        y, x = torch.meshgrid(torch.arange(n) - n // 2, torch.arange(n) - n // 2, indexing="ij")
        for th in (0, math.pi / 4, math.pi / 2, 3 * math.pi / 4):
            u = x * math.cos(th) + y * math.sin(th)
            g = torch.exp(-(x ** 2 + y ** 2) / (2 * sig ** 2))
            ks.append((g * torch.cos(2 * math.pi * f * u), g * torch.sin(2 * math.pi * f * u), n))
    return ks


BANK = gabor_bank()


def feats(batch):  # (B, S, S, 3) uint8 -> (B, 454)
    x = torch.from_numpy(batch).to(dev).float().permute(0, 3, 1, 2) / 255.0
    R, G, B = x[:, 0], x[:, 1], x[:, 2]
    L, RG, BY = (R + G + B) / 3, R - G, B - (R + G) / 2
    opp = torch.stack([L, RG, BY], 1)
    thumb = F.adaptive_avg_pool2d(opp, 8).flatten(1)
    Lc = (L - L.mean((1, 2), keepdim=True))[:, None]
    en = []
    for kc, ks, n in BANK:
        k = torch.stack([kc, ks])[:, None].to(dev)
        r = F.conv2d(Lc, k, padding=n // 2)
        en.append(F.adaptive_avg_pool2d((r ** 2).sum(1, keepdim=True).sqrt(), 4).flatten(1))
    glob = torch.stack([L.mean((1, 2)), L.std((1, 2)), RG.mean((1, 2)), BY.mean((1, 2)),
                        torch.sqrt(RG ** 2 + BY ** 2).mean((1, 2)), (L[:, :, 1:] - L[:, :, :-1]).abs().mean((1, 2))], 1)
    return torch.cat([thumb, torch.cat(en, 1), glob], 1).cpu()


def run(part):
    files = [f for d in sorted((src / part).iterdir()) if d.is_dir() for f in sorted(d.glob("*.jpg"))]
    rows = []
    with ThreadPoolExecutor(6) as ex:
        for i in range(0, len(files), 512):
            rows.append(feats(np.stack(list(ex.map(load, files[i : i + 512])))))
    return torch.cat(rows), files


tr, ftr = run("training_images")
te, fte = run("test_images")
mu, sd = tr.mean(0), tr.std(0) + 1e-6
out.mkdir(parents=True, exist_ok=True)
torch.save(((tr - mu) / sd).float(), out / "lowlevel_train.pt")
torch.save(((te - mu) / sd).float(), out / "lowlevel_test.pt")
print(tr.shape, te.shape, ftr[0].name, ftr[10].name, fte[0].name)
