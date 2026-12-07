"""D1: does masked-EEG test-time training move a new subject toward better retrieval?

Leave-one-subject-out on THINGS-EEG2.

Stage A trains one subject-agnostic T2e2 encoder on the other nine subjects with
the joint loss ``clip + recon_weight * masked_reconstruction``. The epoch is
selected on validation concepts of the *training* subjects only.

Stage B freezes the encoder and updates only a zero-initialised 63x63 spatial
adapter on the held-out subject. Each condition runs K inner steps:

- ``recon``: masked reconstruction on the held-out subject's unlabelled trials
  (plain TTT).
- ``recon_wrong``: the same, on a training subject's trials (a subject-specificity
  control).
- ``oracle``: the retrieval loss on the held-out subject's labelled
  training-concept images. This is the adapter's capacity, not a valid method.

At recorded steps it logs the masked loss on fixed trials, the retrieval loss
and Top-1/Top-5 on the held-out subject's validation concepts (10 folds, 2,000
queries, never used for TTT), and the gradient cosine
rho = cos(grad L_rec, grad L_ret) w.r.t. the adapter. The transfer slope beta
(PrimeTTT, Fig. 1a) is derived from the trajectory. Test-set numbers are
descriptive only and are never used for any choice.

Resumable: stage A keeps one rolling checkpoint, and finished stages are skipped.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from bci.adapt.data import (
    Features, SubjectData, concept_split, fold_queries, images_of, load_features, load_subject,
    random_rep_average,
)
from bci.adapt.model import AdaptATMS, apply_adapter, clip_loss, masked_recon_loss, patch_mask, top_k


def save_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def atomic_torch_save(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


# --------------------------------------------------------------------------- stage A


def gather_batch(subjects: list[SubjectData], images: np.ndarray, subj_idx: np.ndarray) -> torch.Tensor:
    out = torch.empty((len(images),) + tuple(subjects[0].train.shape[1:]), dtype=torch.float16)
    for s, data in enumerate(subjects):
        rows = np.nonzero(subj_idx == s)[0]
        if len(rows):
            out[torch.from_numpy(rows)] = data.train[torch.from_numpy(images[rows])]
    return out


@torch.no_grad()
def val_top1(model: AdaptATMS, data: SubjectData, feats: Features, val_concepts: np.ndarray,
             device: torch.device, folds: range = range(1)) -> tuple[float, float]:
    model.eval()
    t1 = t5 = 0.0
    for j in folds:
        queries, images = fold_queries(data.train, val_concepts, j)
        emb = model.embed(queries.to(device))
        a, b = top_k(emb, feats.train_img[torch.from_numpy(images)].to(device))
        t1, t5 = t1 + a, t5 + b
    return t1 / len(folds), t5 / len(folds)


def train_stage_a(cfg: dict, fold_dir: Path, train_subjects: list[SubjectData], heldout: SubjectData,
                  feats: Features, train_concepts: np.ndarray, val_concepts: np.ndarray,
                  device: torch.device) -> Path:
    tc, mc = cfg["train"], cfg["model"]
    best_path = fold_dir / "stageA_best.pt"
    done_path = fold_dir / "stageA_done.json"
    if done_path.exists():
        return best_path
    ckpt_path = fold_dir / "stageA_ckpt.pt"

    torch.manual_seed(cfg["seed"])
    model = AdaptATMS(**mc).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    warm, total = tc["warmup_epochs"], tc["max_epochs"]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: (e + 1) / warm if e < warm else
                                              0.5 * (1 + math.cos(math.pi * min(1.0, (e - warm) / max(1, total - warm)))))
    rng = np.random.RandomState(cfg["seed"])
    gen = torch.Generator().manual_seed(cfg["seed"])
    state = {"epoch": 0, "best": -1.0, "best_epoch": -1, "bad": 0, "history": []}
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        rng.set_state(ck["np_rng"]); gen.set_state(ck["torch_gen"]); torch.set_rng_state(ck["torch_rng"])
        state = ck["state"]
        print(f"resumed stage A at epoch {state['epoch']}", flush=True)

    train_images = images_of(train_concepts)
    n_subj = len(train_subjects)
    batch = tc["batch_size"]
    steps = tc.get("steps_per_epoch") or (n_subj * len(train_images)) // batch
    img_feat, txt_feat = feats.train_img.to(device), feats.train_txt.to(device)
    alpha, lam = tc["alpha"], tc["recon_weight"]

    while state["epoch"] < total and state["bad"] < tc["patience"]:
        model.train()
        t0, run = time.time(), {"loss": 0.0, "clip": 0.0, "rec": 0.0}
        order = rng.permutation(len(train_images))
        pos = 0
        for _ in range(steps):
            if pos + batch > len(order):
                order, pos = rng.permutation(len(train_images)), 0
            imgs = train_images[order[pos : pos + batch]]
            pos += batch
            subj = rng.randint(0, n_subj, size=batch)
            x = random_rep_average(gather_batch(train_subjects, imgs, subj).to(device, non_blocking=True), gen)
            idx = torch.from_numpy(imgs).to(device)
            emb = model.embed(x)
            scale = model.logit_scale
            loss_clip = alpha * clip_loss(emb, img_feat[idx], scale) + (1 - alpha) * clip_loss(emb, txt_feat[idx // 10], scale)
            loss = loss_clip
            if lam > 0:
                mask = patch_mask(x.size(0), x.size(1), x.size(2), tc["mask_patch"], tc["mask_ratio"], gen, device)
                loss_rec = masked_recon_loss(model, x, mask)
                loss = loss + lam * loss_rec
                run["rec"] += float(loss_rec.detach())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
            opt.step()
            run["loss"] += float(loss.detach()); run["clip"] += float(loss_clip.detach())
        sched.step()
        state["epoch"] += 1
        tr = [val_top1(model, s, feats, val_concepts, device) for s in train_subjects]
        val1 = float(np.mean([t[0] for t in tr])); val5 = float(np.mean([t[1] for t in tr]))
        ho1, ho5 = val_top1(model, heldout, feats, val_concepts, device)  # descriptive, not used
        rec = {"epoch": state["epoch"], "secs": round(time.time() - t0, 1),
               **{k: v / steps for k, v in run.items()}, "val_top1": val1, "val_top5": val5,
               "heldout_val_top1": ho1, "heldout_val_top5": ho5}
        state["history"].append(rec)
        print(json.dumps(rec), flush=True)
        if val1 > state["best"]:
            state.update(best=val1, best_epoch=state["epoch"], bad=0)
            atomic_torch_save(model.state_dict(), best_path)
        else:
            state["bad"] += 1
        atomic_torch_save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                           "np_rng": rng.get_state(), "torch_gen": gen.get_state(),
                           "torch_rng": torch.get_rng_state(), "state": state}, ckpt_path)

    save_json(done_path, {"best_epoch": state["best_epoch"], "best_val_top1": state["best"],
                          "history": state["history"]})
    ckpt_path.unlink(missing_ok=True)  # keep only the selected weights
    return best_path


# --------------------------------------------------------------------------- stage B


class Probe:
    """Held-out subject's validation concepts: 10 folds x 200 repetition-averaged queries."""

    def __init__(self, data: SubjectData, feats: Features, val_concepts: np.ndarray, device: torch.device):
        self.queries, self.gallery = [], []
        for j in range(10):
            q, images = fold_queries(data.train, val_concepts, j)
            self.queries.append(q.to(device))
            self.gallery.append(feats.train_img[torch.from_numpy(images)].to(device))
        self.test_q = data.test.float().mean(dim=1).to(device)
        self.test_g = feats.test_img.to(device)


def ret_loss_and_grad(model, probe: Probe, w, b):
    total = 0.0
    gw, gb = torch.zeros_like(w), torch.zeros_like(b)
    for q, g in zip(probe.queries, probe.gallery):
        loss = clip_loss(model.embed(apply_adapter(q, w, b)), g, model.logit_scale) / len(probe.queries)
        dw, db = torch.autograd.grad(loss, [w, b])
        gw += dw; gb += db; total += float(loss)
    return total, torch.cat([gw.flatten(), gb.flatten()])


@torch.no_grad()
def probe_metrics(model, probe: Probe, w, b) -> dict:
    t1 = t5 = 0.0
    for q, g in zip(probe.queries, probe.gallery):
        a, c = top_k(model.embed(apply_adapter(q, w, b)), g)
        t1, t5 = t1 + a / 10, t5 + c / 10
    s1, s5 = top_k(model.embed(apply_adapter(probe.test_q, w, b)), probe.test_g)
    # Pairing-shuffle control: permute the gallery once; Top-1 should be near 1/200.
    perm = torch.randperm(probe.gallery[0].size(0), generator=torch.Generator().manual_seed(0))
    sh1, _ = top_k(model.embed(apply_adapter(probe.queries[0], w, b)), probe.gallery[0][perm.to(probe.gallery[0].device)])
    return {"val_top1": t1, "val_top5": t5, "test_top1_descriptive": s1, "test_top5_descriptive": s5,
            "shuffle_val_top1": sh1}


def single_trials(data: SubjectData, images: np.ndarray, n: int, rng: np.random.RandomState) -> torch.Tensor:
    pick = rng.choice(images, size=n, replace=True)
    reps = rng.randint(0, data.train.shape[1], size=n)
    return data.train[torch.from_numpy(pick), torch.from_numpy(reps)].float()


def run_condition(model, cond: str, lr: float, cfg: dict, heldout: SubjectData, other: SubjectData,
                  feats: Features, train_images: np.ndarray, probe: Probe, device) -> dict:
    tt = cfg["ttt"]
    seed = cfg["seed"] + 7
    rng = np.random.RandomState(seed)
    gen = torch.Generator().manual_seed(seed)
    nC = heldout.train.shape[2]
    w = torch.zeros(nC, nC, device=device, requires_grad=True)
    b = torch.zeros(nC, device=device, requires_grad=True)
    opt = torch.optim.SGD([w, b], lr=lr) if tt["optimizer"] == "sgd" else torch.optim.Adam([w, b], lr=lr)
    # Fixed held-out-subject trials and masks for measuring L_rec along the trajectory.
    eval_x = single_trials(heldout, train_images, tt["eval_batch"], np.random.RandomState(seed + 1)).to(device)
    eval_m = patch_mask(eval_x.size(0), nC, eval_x.size(2), cfg["train"]["mask_patch"], cfg["train"]["mask_ratio"],
                        torch.Generator().manual_seed(seed + 2), device)
    source = other if cond == "recon_wrong" else heldout
    traj = []
    for k in range(tt["steps"] + 1):
        if k in tt["record"]:
            rec_loss = masked_recon_loss(model, apply_adapter(eval_x, w, b), eval_m)
            g_rec = torch.cat([t.flatten() for t in torch.autograd.grad(rec_loss, [w, b])])
            ret, g_ret = ret_loss_and_grad(model, probe, w, b)
            rho = float(torch.nn.functional.cosine_similarity(g_rec, g_ret, dim=0))
            traj.append({"step": k, "L_rec": float(rec_loss), "L_ret": ret, "rho": rho,
                         "grad_rec_norm": float(g_rec.norm()), "grad_ret_norm": float(g_ret.norm()),
                         "adapter_norm": float(torch.cat([w.flatten(), b.flatten()]).norm()),
                         **probe_metrics(model, probe, w, b)})
        if k == tt["steps"]:
            break
        if cond in ("recon", "recon_wrong"):
            x = single_trials(source, train_images, tt["batch"], rng).to(device)
            m = patch_mask(x.size(0), nC, x.size(2), cfg["train"]["mask_patch"], cfg["train"]["mask_ratio"], gen, device)
            loss = masked_recon_loss(model, apply_adapter(x, w, b), m)
        elif cond == "oracle":
            imgs = rng.choice(train_images, size=tt["batch"], replace=False)
            x = random_rep_average(heldout.train[torch.from_numpy(imgs)].to(device), gen)
            loss = clip_loss(model.embed(apply_adapter(x, w, b)), feats.train_img[torch.from_numpy(imgs)].to(device),
                             model.logit_scale)
        else:
            raise ValueError(cond)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    d_rec = np.array([traj[0]["L_rec"] - t["L_rec"] for t in traj])
    d_ret = np.array([traj[0]["L_ret"] - t["L_ret"] for t in traj])
    beta = float((d_rec @ d_ret) / (d_rec @ d_rec)) if (d_rec @ d_rec) > 0 else float("nan")
    return {"condition": cond, "lr": lr, "beta": beta, "trajectory": traj}


def stage_b(cfg: dict, fold_dir: Path, best_path: Path, heldout: SubjectData, other: SubjectData,
            feats: Features, train_concepts: np.ndarray, val_concepts: np.ndarray, device) -> None:
    out_path = fold_dir / "stageB.json"
    done = json.loads(out_path.read_text()) if out_path.exists() else {"runs": []}
    finished = {(r["condition"], r["lr"]) for r in done["runs"]}
    model = AdaptATMS(**cfg["model"]).to(device)
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    probe = Probe(heldout, feats, val_concepts, device)
    train_images = images_of(train_concepts)
    for cond in cfg["ttt"]["conditions"]:
        for lr in cfg["ttt"]["lrs"][cond]:
            if (cond, lr) in finished:
                continue
            t0 = time.time()
            res = run_condition(model, cond, lr, cfg, heldout, other, feats, train_images, probe, device)
            res["secs"] = round(time.time() - t0, 1)
            first, last = res["trajectory"][0], res["trajectory"][-1]
            print(f"{heldout.name} {cond} lr={lr}: beta={res['beta']:.3f} rho0={first['rho']:.3f} "
                  f"val_top1 {first['val_top1']:.4f}->{last['val_top1']:.4f} L_rec {first['L_rec']:.4f}->{last['L_rec']:.4f}",
                  flush=True)
            done["runs"].append(res)
            save_json(out_path, done)
    done["complete"] = True
    save_json(out_path, done)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--folds", default=None, help="comma-separated held-out subjects; default = config folds")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    root = Path(os.environ.get("BCI_COMPACT_ROOT", cfg.get("data_root", "")))
    run_dir = Path(args.run_dir)
    save_json(run_dir / "config.json", cfg)
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "4")))
    device = torch.device(args.device)
    feats = load_features(root)
    train_concepts, val_concepts = concept_split(cfg["split_seed"], cfg["n_val"])
    subjects = {s: load_subject(root, s) for s in cfg["subjects"]}
    folds = args.folds.split(",") if args.folds else cfg["folds"]
    for h in folds:
        fold_dir = run_dir / f"fold-{h}"
        if (fold_dir / "stageB.json").exists() and json.loads((fold_dir / "stageB.json").read_text()).get("complete"):
            print(f"{h} complete, skipping", flush=True)
            continue
        train_subjects = [subjects[s] for s in cfg["subjects"] if s != h]
        best = train_stage_a(cfg, fold_dir, train_subjects, subjects[h], feats, train_concepts, val_concepts, device)
        stage_b(cfg, fold_dir, best, subjects[h], train_subjects[0], feats, train_concepts, val_concepts, device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
