"""Layer features of a torchvision ImageNet model for THINGS-EEG2 images (ATM row order). Conv maps are average-
pooled to 4x4; ViT token maps to the 14x14 patch grid pooled 4x4 plus the class token. Each layer is PCA-reduced to
512 dims on the training images and z-scored. Writes <out>/<model>_<tag>_{train,test}.pt.

python scripts/image_features.py <images_set dir> <weights dir> <out dir> <model> <module>=<tag> [...]
e.g. ... alexnet features.5=c2 features.12=c5
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, torch, torchvision
import torch.nn.functional as F
from PIL import Image

src, wdir, out, arch = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
layers = dict(a.split("=") for a in sys.argv[5:])
dev = torch.device("cuda")
net = getattr(torchvision.models, arch)()
wfile = next(p for p in wdir.glob("*.pth") if p.name.startswith(arch.split("_")[0] if arch != "convnext_tiny" else "convnext_tiny") and (arch != "vit_b_16" or "vit_b_16" in p.name))
net.load_state_dict(torch.load(wfile, map_location="cpu", weights_only=True))
net = net.to(dev).eval()
print("weights", wfile.name, flush=True)
mean = torch.tensor([0.485, 0.456, 0.406], device=dev)[:, None, None]
std = torch.tensor([0.229, 0.224, 0.225], device=dev)[:, None, None]
grab = {}
mods = dict(net.named_modules())
for name in layers:
    mods[name].register_forward_hook(lambda m, i, o, name=name: grab.__setitem__(name, o))


def pool(o):
    if o.dim() == 4:
        return F.adaptive_avg_pool2d(o, 4).flatten(1)
    cls, tok = o[:, 0], o[:, 1:]  # ViT (B, 1 + 196, D)
    g = int(tok.size(1) ** 0.5)
    tok = tok.transpose(1, 2).reshape(o.size(0), -1, g, g)
    return torch.cat([cls, F.adaptive_avg_pool2d(tok, 4).flatten(1)], 1)


def load(p):
    return np.asarray(Image.open(p).convert("RGB").resize((224, 224), Image.BILINEAR), dtype=np.uint8)


@torch.no_grad()
def run(part):
    files = [f for d in sorted((src / part).iterdir()) if d.is_dir() for f in sorted(d.glob("*.jpg"))]
    acc = {n: [] for n in layers}
    with ThreadPoolExecutor(6) as ex:
        for i in range(0, len(files), 256):
            x = torch.from_numpy(np.stack(list(ex.map(load, files[i : i + 256])))).to(dev).float().permute(0, 3, 1, 2)
            net((x / 255 - mean) / std)
            for n in layers:
                acc[n].append(pool(grab[n]).half().cpu())
    return {n: torch.cat(v).float() for n, v in acc.items()}


tr, te = run("training_images"), run("test_images")
out.mkdir(parents=True, exist_ok=True)
for n, tag in layers.items():
    a, b = tr[n].to(dev), te[n].to(dev)
    mu = a.mean(0)
    q = min(512, a.size(1))
    _, _, V = torch.pca_lowrank(a - mu, q=q, center=False, niter=4)
    pa, pb = (a - mu) @ V, (b - mu) @ V
    m, s = pa.mean(0), pa.std(0) + 1e-6
    torch.save(((pa - m) / s).cpu(), out / f"{arch}_{tag}_train.pt")
    torch.save(((pb - m) / s).cpu(), out / f"{arch}_{tag}_test.pt")
    print(f"{arch} {n} -> {tag}: {a.size(1)} dims -> {q}", flush=True)
