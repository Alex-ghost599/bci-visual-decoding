"""Offline visual-teacher feature extraction with strict metadata ordering."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader, Dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--teacher", choices=["clip", "dinov2", "clip_blur", "clip_mid"], required=True)
    parser.add_argument("--split", choices=["train", "test"], required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--sample", type=int, default=0)
    parser.add_argument("--blur-sigmas", default="1.5,4.0,8.0")
    parser.add_argument("--official", default=None, help="official feature .pt for cosine audit")
    parser.add_argument("--preprocess", choices=["val", "train"], default="val")
    parser.add_argument("--layer", type=int, default=-4, help="CLIP transformer block for clip_mid")
    return parser.parse_args()


class ImageList(Dataset):
    def __init__(self, paths: list[Path], transform, blur_sigmas: list[float] | None = None):
        self.paths = paths
        self.transform = transform
        self.blur_sigmas = blur_sigmas

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        image = Image.open(self.paths[index]).convert("RGB")
        if self.blur_sigmas:
            tensors = []
            for sigma in self.blur_sigmas:
                blurred = image.filter(ImageFilter.GaussianBlur(radius=float(sigma)))
                tensors.append(self.transform(blurred))
            return torch.stack(tensors, 0)
        return self.transform(image)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_paths(root: Path, split: str) -> tuple[list[Path], list[str]]:
    metadata = np.load(root / "images" / "image_metadata.npy", allow_pickle=True).item()
    if split == "train":
        concepts = metadata["train_img_concepts"]
        names = metadata["train_img_files"]
        base = root / "images" / "training_images"
    else:
        concepts = metadata["test_img_concepts"]
        names = metadata["test_img_files"]
        base = root / "images" / "test_images"
    paths = [base / concept / name for concept, name in zip(concepts, names)]
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} missing images, first={missing[:3]}")
    return paths, names


def load_clip(weights: Path, device: torch.device, preprocess: str = "val"):
    import open_clip

    model, preprocess_train, preprocess_val = open_clip.create_model_and_transforms(
        "ViT-H-14",
        pretrained=str(weights),
        precision="fp32",
        device=device,
    )
    model.eval()
    return model, (preprocess_train if preprocess == "train" else preprocess_val)


def load_dinov2(weights: Path, device: torch.device):
    import timm
    from timm.data import create_transform, resolve_data_config

    model = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=False, num_classes=0)
    state = torch.load(weights, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"DINOv2 state mismatch: missing={len(missing)} unexpected={len(unexpected)}")
    config = resolve_data_config({}, model=model)
    transform = create_transform(**config, is_training=False)
    model.to(device).eval()
    return model, transform, config


@torch.no_grad()
def main() -> int:
    args = parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    root = Path(args.data_root)
    paths, names = build_paths(root, args.split)
    if args.sample:
        paths = paths[: args.sample]
        names = names[: args.sample]
    blurs = [float(value) for value in args.blur_sigmas.split(",") if value.strip()]
    if args.teacher != "clip_blur":
        blurs = []
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    weights = Path(args.weights)
    if args.teacher in {"clip", "clip_blur", "clip_mid"}:
        model, transform = load_clip(weights, device, args.preprocess)
        captured = {}
        if args.teacher == "clip_mid":
            blocks = model.visual.transformer.resblocks
            block = blocks[args.layer]
            def hook(_module, _inputs, output):
                captured["tokens"] = output[0] if isinstance(output, tuple) else output
            block.register_forward_hook(hook)
    else:
        model, transform, data_config = load_dinov2(weights, device)
    dataset = ImageList(paths, transform, blurs or None)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)
    chunks = []
    for batch_index, batch in enumerate(loader, start=1):
        batch = batch.to(device, non_blocking=True)
        if args.teacher == "dinov2":
            features = model(batch)
        elif args.teacher == "clip_blur":
            b, k, c, h, w = batch.shape
            features = model.encode_image(batch.reshape(b * k, c, h, w)).reshape(b, k, -1)
        elif args.teacher == "clip_mid":
            model.encode_image(batch)
            tokens = captured["tokens"]
            features = tokens[:, 1:, :].mean(dim=1)
        else:
            features = model.encode_image(batch)
        chunks.append(torch.nn.functional.normalize(features.float(), dim=-1).cpu())
        if batch_index % 20 == 0:
            print(f"  batch {batch_index}/{len(loader)}", flush=True)
    features = torch.cat(chunks, 0)
    payload = {
        "teacher": args.teacher if args.teacher != "clip_mid" else f"clip_mid_layer_{args.layer}",
        "split": args.split,
        "feature_dim": int(features.shape[-1]),
        "files": names,
        "img_features": features,
        "weights": str(weights),
        "weights_sha256": sha256(weights),
        "blur_sigmas": blurs,
    }
    if args.teacher == "dinov2":
        payload["data_config"] = {k: str(v) for k, v in data_config.items()}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output)
    print(f"saved {output} shape={tuple(features.shape)}", flush=True)

    if args.official:
        official = torch.load(args.official, map_location="cpu", weights_only=False)["img_features"].float()
        official = torch.nn.functional.normalize(official, dim=-1)
        n = min(features.shape[0], official.shape[0])
        cos = (features[:n] * official[:n]).sum(dim=-1) if features.dim() == 2 else None
        if cos is not None:
            nearest = (features[:n] @ official[:n].t()).argmax(dim=1)
            top1_match = (nearest == torch.arange(n)).float().mean()
            report = {
                "n": int(n),
                "cos_mean": float(cos.mean()),
                "cos_min": float(cos.min()),
                "cos_max": float(cos.max()),
                "fraction_above_0.99": float((cos > 0.99).float().mean()),
                "top1_match_rate": float(top1_match),
            }
            print(json.dumps(report, indent=2), flush=True)
            output.with_suffix(".audit.json").write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
