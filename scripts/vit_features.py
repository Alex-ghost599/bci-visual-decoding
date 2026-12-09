"""SESAME target features: mean-pooled patch tokens (class token excluded) of one block of a frozen vision model,
for the THINGS-EEG2 training (16540) and test (200) images in ATM row order. Raw float32, no PCA.
Writes <out>/<name>_{train,test}.pt. Run with the bci-local venv (transformers, open_clip).

python scripts/vit_features.py <images_set dir> <hf dir> <out dir> {internvit6b,bigg14,vith14,dinov2g}
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import torch
from PIL import Image

src, hf, out, which = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
dev = torch.device("cuda")
out.mkdir(parents=True, exist_ok=True)


def files(part):
    return [f for d in sorted((src / part).iterdir()) if d.is_dir() for f in sorted(d.glob("*.jpg"))]


if which == "internvit6b":
    from transformers import AutoConfig, AutoModel
    import torchvision.transforms as T
    d = hf / "OpenGVLab/InternViT-6B-448px-V1-5"
    cfg = AutoConfig.from_pretrained(d, trust_remote_code=True)  # code reviewed: plain model definition
    cfg.use_flash_attn = False
    net = AutoModel.from_pretrained(d, config=cfg, trust_remote_code=True, torch_dtype=torch.bfloat16).to(dev).eval()
    net.encoder.layers = net.encoder.layers[:31]  # only blocks up to 31 are used
    tf = T.Compose([T.Resize(448, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(448), T.ToTensor(),
                    T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
    layers = {20: "internvit6b_l20", 28: "internvit6b_l28", 31: "internvit6b_l31"}
    bs = 16

    def feats(x):
        hs = net(pixel_values=x.to(torch.bfloat16), output_hidden_states=True).hidden_states
        return {n: hs[k][:, 1:].float().mean(1) for k, n in layers.items()}
elif which in ("bigg14", "vith14"):
    import open_clip
    arch, repo, layer = {"bigg14": ("ViT-bigG-14", "laion/CLIP-ViT-bigG-14-laion2B-39B-b160k", 27),
                         "vith14": ("ViT-H-14", "laion/CLIP-ViT-H-14-laion2B-s32B-b79K", 10)}[which]
    net, _, tf = open_clip.create_model_and_transforms(arch, pretrained=str(hf / repo / "open_clip_model.safetensors"))
    net = net.visual.to(dev).eval().to(torch.bfloat16)
    grab = {}
    net.transformer.resblocks[layer - 1].register_forward_hook(lambda m, i, o: grab.__setitem__("x", o))
    bs = 64

    def feats(x):
        net(x.to(torch.bfloat16))
        o = grab["x"]
        if o.size(0) != x.size(0):  # (L, B, D) layout
            o = o.transpose(0, 1)
        return {f"{which}_l{layer}": o[:, 1:].float().mean(1)}
elif which == "dinov2g":
    from transformers import Dinov2Model
    import torchvision.transforms as T
    net = Dinov2Model.from_pretrained(hf / "facebook/dinov2-giant", torch_dtype=torch.bfloat16).to(dev).eval()
    tf = T.Compose([T.Resize(256, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224), T.ToTensor(),
                    T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
    bs = 64

    def feats(x):
        hs = net(pixel_values=x.to(torch.bfloat16), output_hidden_states=True).hidden_states
        return {"dinov2g_l16": hs[16][:, 1:].float().mean(1)}
else:
    raise SystemExit(f"unknown model {which}")


@torch.no_grad()
def run(part):
    fs = files(part)
    acc = {}
    load = lambda p: tf(Image.open(p).convert("RGB"))
    with ThreadPoolExecutor(6) as ex:
        for i in range(0, len(fs), bs):
            x = torch.stack(list(ex.map(load, fs[i : i + bs]))).to(dev)
            for n, v in feats(x).items():
                acc.setdefault(n, []).append(v.cpu())
            if i % (bs * 100) == 0:
                print(f"{which} {part} {i}/{len(fs)}", flush=True)
    return {n: torch.cat(v) for n, v in acc.items()}


tr, te = run("training_images"), run("test_images")
for n in tr:
    torch.save(tr[n], out / f"{n}_train.pt")
    torch.save(te[n], out / f"{n}_test.pt")
    print(n, tuple(tr[n].shape), tuple(te[n].shape), flush=True)
