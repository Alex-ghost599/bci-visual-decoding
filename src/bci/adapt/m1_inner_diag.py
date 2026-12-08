"""M1: which label-free objective moves a new subject toward better retrieval?

Leave-one-subject-out on THINGS-EEG2, reusing D1's stage-A encoders (one per
fold, trained on the other nine subjects, selected on their validation concepts).
The encoder is frozen; only the zero-initialised 63x63 spatial adapter
``x -> x + W x + b`` of the held-out subject changes.

Conditions (all use only the held-out subject's training-concept trials; none
uses image features except ``oracle``):

- ``recon``: masked signal reconstruction (D1's TTT; the negative control).
- ``consistency``: latent masking. The embedding of a patch-masked trial is
  pulled toward the stop-gradient embedding of the full trial (data2vec/JEPA
  with an identity predictor).
- ``equivalence``: two single viewings of the same stimulus are positives,
  other stimuli in the batch negatives (InfoNCE between EEG embeddings). It uses
  stimulus identity, which any calibration session knows, but no image features.
- ``align``: closed form, no steps. Re-colour the held-out subject's spatial
  covariance to the training subjects' mean, ``W = C_train^{1/2} C_h^{-1/2} - I``
  (Euclidean alignment toward a frozen encoder).
- ``align+equivalence``: ``equivalence`` started from the ``align`` adapter.
- ``oracle``: the retrieval loss with labels. The adapter's capacity, not a method.

At recorded steps: the objective on a fixed batch, the retrieval loss, the
gradient cosine rho between the objective and retrieval w.r.t. the adapter, and
validation Top-1 for repetition-averaged queries (D1 protocol) and **single
trials** (the deployment headline), each with and without inductive CSLS.
CSLS hubness is estimated from the held-out subject's unlabelled single trials
of training concepts only. Test numbers are descriptive only.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from bci.adapt.data import Features, SubjectData, concept_split, images_of, load_features, load_subject
from bci.adapt.model import AdaptATMS, apply_adapter, clip_loss, masked_recon_loss, patch_mask
from bci.adapt.ttt_diagnostic import Probe, ret_loss_and_grad, save_json, single_trials

CSLS_K = 10


def sqrtm_psd(c: torch.Tensor, power: float) -> torch.Tensor:
    vals, vecs = torch.linalg.eigh(c.double())
    vals = vals.clamp_min(vals.max() * 1e-6)
    return (vecs * vals.pow(power)) @ vecs.t()


def spatial_cov(data: SubjectData, images: np.ndarray, n: int, seed: int) -> torch.Tensor:
    x = single_trials(data, images, n, np.random.RandomState(seed))
    x = x - x.mean(dim=2, keepdim=True)
    c = torch.einsum("bct,bdt->cd", x.double(), x.double()) / (x.size(0) * x.size(2))
    return c / torch.trace(c) * c.size(0)  # scale-free: EA aligns shape, the encoder saw this scale


def align_adapter(heldout: SubjectData, others: list[SubjectData], images: np.ndarray, n: int, seed: int):
    c_h = spatial_cov(heldout, images, n, seed)
    c_t = torch.stack([spatial_cov(s, images, n, seed + 1 + i) for i, s in enumerate(others)]).mean(0)
    m = sqrtm_psd(c_t, 0.5) @ sqrtm_psd(c_h, -0.5)
    return (m - torch.eye(m.size(0), dtype=m.dtype)).float()


class Evaluator:
    """Validation (10 folds x 200 concepts) and descriptive test metrics, plain and CSLS."""

    def __init__(self, data: SubjectData, feats: Features, val_concepts: np.ndarray, train_images: np.ndarray,
                 device: torch.device, seed: int):
        self.avg, self.single, self.gal = [], [], []
        for j in range(10):
            images = val_concepts * 10 + j
            idx = torch.from_numpy(images)
            self.avg.append(data.train[idx].float().mean(1).to(device))
            self.single.append(data.train[idx, j % data.train.shape[1]].float().to(device))
            self.gal.append(F.normalize(feats.train_img[idx].to(device), dim=1))
        self.test_avg = data.test.float().mean(1).to(device)
        self.test_single = data.test[:, :20].float().to(device)  # 20 single viewings per test image
        self.test_gal = F.normalize(feats.test_img.to(device), dim=1)
        self.pool = single_trials(data, train_images, 2000, np.random.RandomState(seed)).to(device)

    @staticmethod
    def _top1(q: torch.Tensor, g: torch.Tensor, hub: torch.Tensor | None) -> float:
        s = q @ g.t()
        if hub is not None:
            s = 2 * s - hub[None, :]
        return float((s.argmax(1) == torch.arange(s.size(0), device=s.device)).float().mean())

    @torch.no_grad()
    def __call__(self, model: AdaptATMS, w, b) -> dict:
        emb = lambda x: F.normalize(model.embed(apply_adapter(x, w, b)), dim=1)
        pool = emb(self.pool)
        hub = lambda g: (g @ pool.t()).topk(CSLS_K, dim=1).values.mean(1)
        out = {}
        for name, qs in (("avg", self.avg), ("single", self.single)):
            plain = csls = 0.0
            for q, g in zip(qs, self.gal):
                e = emb(q)
                plain += self._top1(e, g, None) / 10
                csls += self._top1(e, g, hub(g)) / 10
            out[f"val_{name}_top1"], out[f"val_{name}_csls_top1"] = plain, csls
        th = hub(self.test_gal)
        out["test_avg_top1_descriptive"] = self._top1(emb(self.test_avg), self.test_gal, None)
        singles = [emb(self.test_single[:, r]) for r in range(self.test_single.size(1))]
        out["test_single_top1_descriptive"] = float(np.mean([self._top1(e, self.test_gal, None) for e in singles]))
        out["test_single_csls_top1_descriptive"] = float(np.mean([self._top1(e, self.test_gal, th) for e in singles]))
        return out


def pair_batch(data: SubjectData, images: np.ndarray, n: int, rng: np.random.RandomState):
    pick = rng.choice(images, size=n, replace=False)
    reps = np.stack([rng.choice(data.train.shape[1], size=2, replace=False) for _ in range(n)])
    idx = torch.from_numpy(pick)
    return data.train[idx, torch.from_numpy(reps[:, 0])].float(), data.train[idx, torch.from_numpy(reps[:, 1])].float()


def objective(model, cond: str, w, b, batch, mask, feats_batch=None, tau: float = 0.1) -> torch.Tensor:
    if cond == "recon":
        return masked_recon_loss(model, apply_adapter(batch, w, b), mask)
    if cond == "consistency":
        x = apply_adapter(batch, w, b)
        with torch.no_grad():
            target = F.normalize(model.embed(x), dim=1)
        pred = F.normalize(model.embed(x.masked_fill(mask, 0.0)), dim=1)
        return (1 - (pred * target).sum(1)).mean()
    if cond == "equivalence":
        a, c = batch
        za = F.normalize(model.embed(apply_adapter(a, w, b)), dim=1)
        zc = F.normalize(model.embed(apply_adapter(c, w, b)), dim=1)
        logits = za @ zc.t() / tau
        labels = torch.arange(logits.size(0), device=logits.device)
        return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels)) / 2
    if cond == "oracle":
        return clip_loss(model.embed(apply_adapter(batch, w, b)), feats_batch, model.logit_scale)
    raise ValueError(cond)


def run_condition(model, cond: str, lr: float, w0, cfg: dict, heldout: SubjectData, feats: Features,
                  train_images: np.ndarray, probe: Probe, ev: Evaluator, device) -> dict:
    tt, tr = cfg["m1"], cfg["train"]
    seed = cfg["seed"] + 11
    rng, gen = np.random.RandomState(seed), torch.Generator().manual_seed(seed)
    nC = heldout.train.shape[2]
    w = w0.clone().to(device).requires_grad_(True)
    b = torch.zeros(nC, device=device, requires_grad=True)
    base = cond.split("+")[-1]
    steps = 0 if base == "align" else tt["steps"]
    opt = torch.optim.SGD([w, b], lr=lr)

    def draw(r: np.random.RandomState, g: torch.Generator, n: int):
        if base == "equivalence":
            a, c = pair_batch(heldout, train_images, n, r)
            return (a.to(device), c.to(device)), None, None
        if base == "oracle":
            imgs = r.choice(train_images, size=n, replace=False)
            x = heldout.train[torch.from_numpy(imgs)].float().mean(1).to(device)
            return x, None, feats.train_img[torch.from_numpy(imgs)].to(device)
        x = single_trials(heldout, train_images, n, r).to(device)
        return x, patch_mask(n, nC, x.size(2), tr["mask_patch"], tr["mask_ratio"], g, device), None

    eval_batch = draw(np.random.RandomState(seed + 1), torch.Generator().manual_seed(seed + 2), tt["eval_batch"])
    traj = []
    for k in range(steps + 1):
        if k in tt["record"] or k == steps:
            rec = {"step": k, **ev(model, w, b)}
            if base != "align":
                l_obj = objective(model, base, w, b, eval_batch[0], eval_batch[1], eval_batch[2])
                g_obj = torch.cat([t.flatten() for t in torch.autograd.grad(l_obj, [w, b])])
                l_ret, g_ret = ret_loss_and_grad(model, probe, w, b)
                rec.update(L_obj=float(l_obj), L_ret=l_ret,
                           rho=float(F.cosine_similarity(g_obj, g_ret, dim=0)),
                           grad_obj_norm=float(g_obj.norm()), grad_ret_norm=float(g_ret.norm()))
            else:
                rec["L_ret"] = ret_loss_and_grad(model, probe, w, b)[0]
            rec["adapter_norm"] = float(torch.cat([w.flatten(), b.flatten()]).norm())
            traj.append(rec)
        if k == steps:
            break
        x, m, f = draw(rng, gen, tt["batch"])
        loss = objective(model, base, w, b, x, m, f)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    beta = float("nan")
    if base != "align" and len(traj) > 1:
        d_obj = np.array([traj[0]["L_obj"] - t["L_obj"] for t in traj])
        d_ret = np.array([traj[0]["L_ret"] - t["L_ret"] for t in traj])
        beta = float((d_obj @ d_ret) / (d_obj @ d_obj)) if (d_obj @ d_obj) > 0 else float("nan")
    return {"condition": cond, "lr": lr, "beta": beta, "trajectory": traj}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage-a-dir", required=True, help="D1 run dir holding fold-*/stageA_best.pt")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--folds", default=None)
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
    train_images = images_of(train_concepts)
    subjects = {s: load_subject(root, s) for s in cfg["subjects"]}
    for h in (args.folds.split(",") if args.folds else cfg["folds"]):
        out_path = run_dir / f"fold-{h}.json"
        done = json.loads(out_path.read_text()) if out_path.exists() else {"runs": []}
        if done.get("complete"):
            print(f"{h} complete, skipping", flush=True)
            continue
        finished = {(r["condition"], r["lr"]) for r in done["runs"]}
        model = AdaptATMS(**cfg["model"]).to(device)
        ckpt = Path(args.stage_a_dir) / f"fold-{h}" / "stageA_best.pt"
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        others = [subjects[s] for s in cfg["subjects"] if s != h]
        probe = Probe(subjects[h], feats, val_concepts, device)
        ev = Evaluator(subjects[h], feats, val_concepts, train_images, device, cfg["seed"] + 3)
        nC = subjects[h].train.shape[2]
        w_align = align_adapter(subjects[h], others, train_images, cfg["m1"]["cov_trials"], cfg["seed"] + 5)
        for cond, lrs in cfg["m1"]["conditions"].items():
            for lr in lrs:
                if (cond, lr) in finished:
                    continue
                t0 = time.time()
                w0 = w_align if cond.startswith("align") else torch.zeros(nC, nC)
                res = run_condition(model, cond, lr, w0, cfg, subjects[h], feats, train_images, probe, ev, device)
                res["secs"] = round(time.time() - t0, 1)
                a, z = res["trajectory"][0], res["trajectory"][-1]
                print(f"{h} {cond} lr={lr}: beta={res['beta']:.3f} rho0={a.get('rho', float('nan')):.3f} "
                      f"single {a['val_single_top1']:.4f}->{z['val_single_top1']:.4f} "
                      f"avg {a['val_avg_top1']:.4f}->{z['val_avg_top1']:.4f} "
                      f"single+csls {z['val_single_csls_top1']:.4f}", flush=True)
                done["runs"].append(res)
                save_json(out_path, done)
        done["complete"] = True
        save_json(out_path, done)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
