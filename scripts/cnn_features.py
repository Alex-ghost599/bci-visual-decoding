"""ResNet-50 (ImageNet, torchvision weights) stage features for THINGS-EEG2 images, ATM row order. Each stage is
average-pooled to 4x4 (stage 4: 2x2), PCA-reduced to 512 dims on the training images, z-scored.
Writes <out>/resnet50_l{1..4}_{train,test}.pt.

python scripts/cnn_features.py <images_set dir> <weights .pth> <out dir>
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, torch, torchvision
import torch.nn.functional as F
from PIL import Image

src, wpath, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
dev = torch.device("cuda")
net = torchvision.models.resnet50()
net.load_state_dict(torch.load(wpath, map_location="cpu", weights_only=True))
net = net.to(dev).eval()
mean = torch.tensor([0.485, 0.456, 0.406], device=dev)[:, None, None]
std = torch.tensor([0.229, 0.224, 0.225], device=dev)[:, None, None]


def load(p):
    return np.asarray(Image.open(p).convert("RGB").resize((224, 224), Image.BILINEAR), dtype=np.uint8)


@torch.no_grad()
def stages(batch):
    x = (torch.from_numpy(batch).to(dev).float().permute(0, 3, 1, 2) / 255 - mean) / std
    x = net.maxpool(net.relu(net.bn1(net.conv1(x))))
    outs = []
    for i, layer in enumerate((net.layer1, net.layer2, net.layer3, net.layer4)):
        x = layer(x)
        outs.append(F.adaptive_avg_pool2d(x, 2 if i == 3 else 4).flatten(1).half().cpu())
    return outs


def run(part):
    files = [f for d in sorted((src / part).iterdir()) if d.is_dir() for f in sorted(d.glob("*.jpg"))]
    acc = [[], [], [], []]
    with ThreadPoolExecutor(6) as ex:
        for i in range(0, len(files), 256):
            for k, o in enumerate(stages(np.stack(list(ex.map(load, files[i : i + 256]))))):
                acc[k].append(o)
    return [torch.cat(a).float() for a in acc]


tr, te = run("training_images"), run("test_images")
out.mkdir(parents=True, exist_ok=True)
for k in range(4):
    a, b = tr[k].to(dev), te[k].to(dev)
    mu = a.mean(0)
    _, _, V = torch.pca_lowrank(a - mu, q=512, center=False, niter=4)
    pa, pb = (a - mu) @ V, (b - mu) @ V
    m, s = pa.mean(0), pa.std(0) + 1e-6
    torch.save(((pa - m) / s).cpu(), out / f"resnet50_l{k + 1}_train.pt")
    torch.save(((pb - m) / s).cpu(), out / f"resnet50_l{k + 1}_test.pt")
    print(f"stage {k + 1}: {tr[k].shape[1]} dims -> 512", flush=True)
