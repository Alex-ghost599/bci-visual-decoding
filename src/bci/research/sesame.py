"""SESAME reimplementation (Forest et al., arXiv 2612.12179), from the paper's description; no code was released.

ATM trunk (electrode tokens, one transformer block, shared subject token, temporal + spatial conv stem) with several
linear-residual projection heads, each aligned by multi-positive InfoNCE to mean-pooled patch tokens of one layer of
a frozen vision model. Training data: per subject, the 4-repetition average of each training image.

Stage 1 (50 epochs, constant lr): real trials, batches of 113 images x all training subjects, SubjectMix
(x <- l x_s + (1 - l) x_s', l ~ Beta(0.5, 0.5), s' another subject, same image).
Stage 2 (30 epochs, cosine lr to 1e-6, new heads at 3x lr): batches of 56 images x (all real subjects + 6 synthetic
subjects). A synthetic trial is m~_v + c_i: c_i = cohort-mean residual of image i (trial minus that subject's mean
ERP, averaged over subjects); m~_v = m_bar + alpha L_e Z L_t^T, a matrix-normal draw around the cohort mean ERP with
spatial / temporal covariances from the subjects' mean-ERP deviations, scaled so E||G||^2 = mean_s ||D_s||^2.
Test: per head, residual-centring vector u = mean_i e(m_bar + c_i) - mean_i t_i is subtracted from the normalised
query embedding; cosine scores are summed over heads.

Not implemented (v1): concept-level loss (-2.8 in the paper's ablation), scalp rotations (-1.2).
"""

from __future__ import annotations

import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from bci.adapt.model import AdaptATMS

FEAT_DIR = "/workspace/data/bci/things-eeg2-atm/features"
STAGE1_HEADS = ("internvit6b_l28", "bigg14_l27", "internvit6b_l20")
STAGE2_HEADS = ("internvit6b_l28", "bigg14_l27", "internvit6b_l31", "vith14_l10", "dinov2g_l16")
MAIN = "internvit6b_l28"
POST = dict(on=os.environ.get("BCI_POST", "1") != "0",
            nets=os.environ.get("BCI_POST_NETS", "/workspace/data/bci/emb/STACKk-nets"), w=1.0)  # posterior hypernetwork ensemble (calibrated tracks)
CFG = dict(epochs1=50, epochs2=30, img1=113, img2=56, n_syn=6, lr=3e-4, wd=1e-4, lr_end=1e-6, new_head_lr=3.0,
           aux_w=0.7, mix=True, centre=True, tau0=0.07,
           rand_k=True)  # proposal A: real trials are averages of a random subset of 1-4 stored repetitions (deployment queries: 1-k viewings)


class Head(torch.nn.Module):
    def __init__(self, d_in, d_out, dropout=0.5):
        super().__init__()
        self.lin = torch.nn.Linear(d_in, d_out)
        self.res = torch.nn.Sequential(torch.nn.GELU(), torch.nn.Linear(d_out, d_out), torch.nn.Dropout(dropout))
        self.norm = torch.nn.LayerNorm(d_out)
        self.log_scale = torch.nn.Parameter(torch.tensor(math.log(1 / CFG["tau0"])))

    def forward(self, h):
        x = self.lin(h)
        return self.norm(x + self.res(x))


class SesameNet(torch.nn.Module):
    def __init__(self, C, T, dims: dict):
        super().__init__()
        self.base = AdaptATMS(num_channels=C, seq_len=T, d_model=T, layers=1)  # ATM trunk, shared subject token
        self.heads = torch.nn.ModuleDict({k: Head(1440, 128) for k in dims})  # 128-d embeddings (paper Sect. 5.2)
        self.img_proj = torch.nn.ModuleDict({k: torch.nn.Linear(d, 128) for k, d in dims.items()})

    def trunk(self, x):
        return self.base.atms.enc_eeg(self.base.tokens(x))  # (B, 1440)


def load_table(name):
    a = torch.load(f"{FEAT_DIR}/{name}_train.pt").float()
    b = torch.load(f"{FEAT_DIR}/{name}_test.pt").float()
    return torch.cat([a, b]) - a.mean(0)  # centred (raw InternViT tokens: pairwise cosine 0.985); learned 128-d projection


def multi_positive_nce(e, t, img_of_trial, scale):
    """e (n, d) trial embeddings, t (B, d) unique image targets, img_of_trial (n,) in [0, B)."""
    t = F.normalize(t, dim=1)  # both sides normalised, tau = 0.07 (GALA's unnormalised EEG side collapsed to chance here)
    logits = F.normalize(e, dim=1) @ t.t() / CFG["tau0"]
    l1 = F.cross_entropy(logits, img_of_trial)
    pos = F.one_hot(img_of_trial, t.size(0)).t().float()  # (B, n)
    l2 = -(pos / pos.sum(1, keepdim=True) * F.log_softmax(logits.t(), dim=1)).sum(1).mean()
    return (l1 + l2) / 2


def train(ctx):
    c, dev = CFG, ctx.device
    torch.manual_seed(ctx.seed)
    rng = np.random.RandomState(ctx.seed)
    X = torch.stack([ctx.eeg[s].to(dev).float().mean(1).half() for s in ctx.subjects])  # (S, N, C, T) 4-rep averages
    S, N, C, T = X.shape
    XR = torch.stack([ctx.eeg[s] for s in ctx.subjects]).to(dev) if c["rand_k"] else None  # (S, N, R, C, T) f16

    def real_trials(subj, rows):
        """4-repetition averages (SESAME) or, with rand_k, averages of a random non-empty subset of the repetitions."""
        if XR is None:
            return X[subj, rows].float()
        R = XR.size(2)
        k = torch.randint(1, R + 1, (rows.numel(), 1), device=dev)
        order = torch.rand(rows.numel(), R, device=dev).argsort(1)
        w = (order < k).float() / k  # (B, R) weights of a random k-subset
        return torch.einsum("br,brct->bct", w, XR[subj, rows].float())
    m = X.float().mean(1)  # subject mean ERPs (S, C, T)
    mbar = m.mean(0)
    D = m - mbar
    cbar = torch.zeros(N, C, T, device=dev, dtype=torch.half)
    for i in range(0, N, 2048):
        cbar[i : i + 2048] = (X[:, i : i + 2048].float() - m[:, None]).mean(0).half()
    Se = torch.einsum("sct,sdt->cd", D, D); Se = Se / Se.trace() + 1e-4 * torch.eye(C, device=dev) / C
    St = torch.einsum("sct,scu->tu", D, D); St = St / St.trace() + 1e-4 * torch.eye(T, device=dev) / T
    Le, Lt = torch.linalg.cholesky(Se), torch.linalg.cholesky(St)
    if XR is not None:  # rand_k trains from the repetitions; the 4-repetition averages were only needed for the statistics
        del X
        torch.cuda.empty_cache()
    alpha = (D.pow(2).sum((1, 2)).mean()).sqrt()

    names = sorted(set(STAGE1_HEADS) | set(STAGE2_HEADS))
    tables = {k: load_table(k) for k in names}
    tgt = {k: v[torch.from_numpy(ctx.images)].to(dev) for k, v in tables.items()}
    model = SesameNet(C, T, {k: v.size(1) for k, v in tables.items()}).to(dev)
    model.tables, model.clip_table = tables, None
    model._C, model._T = C, T
    from pathlib import Path
    from bci.adapt.data import load_features
    model.clip_table = torch.cat([ctx.img_feat.float(), load_features(Path("/workspace/data/bci/things-eeg2-atm/compact")).test_img.float()])

    def batch_real(imgs):
        rows = imgs.repeat(S)
        subj = torch.arange(S, device=dev).repeat_interleave(imgs.numel())
        x = real_trials(subj, rows)
        if c["mix"]:
            other = (subj + torch.from_numpy(rng.randint(1, S, rows.numel())).to(dev)) % S
            lam = torch.from_numpy(rng.beta(0.5, 0.5, rows.numel())).float().to(dev)[:, None, None]
            x = lam * x + (1 - lam) * real_trials(other, rows)
        return x, torch.arange(imgs.numel(), device=dev).repeat(S)

    def batch_syn(imgs):
        G = alpha * Le @ torch.randn(c["n_syn"], C, T, device=dev) @ Lt.t()  # (V, C, T)
        x = (mbar + G)[:, None] + cbar[imgs].float()[None]  # (V, B, C, T)
        return x.flatten(0, 1), torch.arange(imgs.numel(), device=dev).repeat(c["n_syn"])

    def run_stage(heads, epochs, n_img, synthetic, new_heads):
        params = [{"params": list(model.base.parameters()), "lr": c["lr"]}]
        for k in heads:
            params.append({"params": list(model.heads[k].parameters()) + list(model.img_proj[k].parameters()), "lr": c["lr"] * (c["new_head_lr"] if k in new_heads else 1.0)})
        base_lr = [g["lr"] for g in params]
        opt = torch.optim.AdamW(params, weight_decay=c["wd"])
        steps = epochs * (N // n_img)
        for step in range(steps):
            if synthetic:  # cosine to lr_end
                f = 0.5 * (1 + math.cos(math.pi * step / steps))
                for g, b in zip(opt.param_groups, base_lr):
                    g["lr"] = c["lr_end"] + (b - c["lr_end"]) * f
            imgs = torch.from_numpy(rng.choice(N, n_img, replace=False)).to(dev)
            x, idx = batch_real(imgs)
            if synthetic:
                xs, ids = batch_syn(imgs)
                x, idx = torch.cat([x, xs]), torch.cat([idx, ids])
            h = model.trunk(x)
            loss = 0.0
            for k in heads:
                w = 1.0 if k == MAIN else c["aux_w"]
                hd = model.heads[k]
                loss = loss + w * multi_positive_nce(hd(h), model.img_proj[k](tgt[k][imgs]), idx, None)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step % 1000 == 0:
                print(f"{'stage2' if synthetic else 'stage1'} step {step}/{steps} loss {loss.item():.3f}", flush=True)

    t0 = time.time()
    model.train()
    run_stage(STAGE1_HEADS, c["epochs1"], c["img1"], False, ())
    if c["epochs2"]:
        run_stage(STAGE2_HEADS, c["epochs2"], c["img2"], True, tuple(k for k in STAGE2_HEADS if k not in STAGE1_HEADS))
    model.eval()
    model.test_heads = STAGE2_HEADS if c["epochs2"] else STAGE1_HEADS
    model.u = {}
    if c["centre"]:  # residual-centring vector per head
        with torch.no_grad():
            acc = {k: 0.0 for k in model.test_heads}
            for i in range(0, N, 1024):
                h = model.trunk(mbar[None] + cbar[i : i + 1024].float())
                for k in model.test_heads:
                    acc[k] = acc[k] + F.normalize(model.heads[k](h), dim=1).sum(0)
            for k in model.test_heads:
                model.u[k] = acc[k] / N - F.normalize(model.img_proj[k](tgt[k]), dim=1).mean(0)
    with torch.no_grad():
        model.tmean = {k: F.normalize(model.img_proj[k](tgt[k]), dim=1).mean(0) for k in model.test_heads}
    print(f"trained SESAME ({c['epochs1']}+{c['epochs2']} epochs) in {time.time() - t0:.0f}s", flush=True)
    return model


class Predictor:
    def __init__(self, model, device, u=None, A=None):
        self.m, self.A = model, A
        self.u = model.u if u is None else u
        self.C = F.normalize(model.clip_table.to(device), dim=1)
        self.T = {k: model.tables[k].to(device) for k in model.test_heads}

    @torch.no_grad()
    def scores(self, q, gallery):
        sim, idx = (F.normalize(gallery, dim=1) @ self.C.t()).max(1)
        assert sim.min() > 0.999, "gallery image not in the feature table"
        h = self.m.trunk(q if self.A is None else q + torch.einsum("ij,bjt->bit", self.A, q))
        s = 0.0
        for k in self.m.test_heads:
            e = F.normalize(self.m.heads[k](h), dim=1)
            if k in self.u:
                e = e - self.u[k]
            s = s + F.normalize(e, dim=1) @ F.normalize(self.m.img_proj[k](self.T[k][idx]), dim=1).t()
        return s


def adapt(model, unlabeled, calib, device, post=None):
    # label-free recentring (paper App. C diagnostic, allowed in our protocol): the new user's own unlabelled trials
    with torch.no_grad():
        h = torch.cat([model.trunk(x.to(device).float()) for x in unlabeled.split(1000)])
        u = {k: F.normalize(model.heads[k](h), dim=1).mean(0) - model.tmean[k] for k in model.test_heads}
    if calib is None:
        return Predictor(model, device, u)
    # calibration: per-user spatial adapter x -> x + A x (A = 0 at start), contrastive on the labelled trials
    x, f = calib[0].to(device).float(), calib[1].to(device).float()
    C = F.normalize(model.clip_table.to(device), dim=1)
    sim, rows = (F.normalize(f, dim=1) @ C.t()).max(1)
    assert sim.min() > 0.999, "calibration image not in the feature table"
    with torch.no_grad():
        T = {k: F.normalize(model.img_proj[k](model.tables[k].to(device)[rows]), dim=1) for k in model.test_heads}
    A = torch.zeros(x.size(1), x.size(1), device=device, requires_grad=True)
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    opt = torch.optim.SGD([A], lr=0.02 * min(1.0, (x.size(0) / 300) ** 0.5))
    g = torch.Generator().manual_seed(0)
    for _ in range(50):
        i = torch.randperm(x.size(0), generator=g)[:256].to(device)
        h = model.trunk(x[i] + torch.einsum("ij,bjt->bit", A, x[i]))
        loss = 0.0
        for k in model.test_heads:
            e = F.normalize(F.normalize(model.heads[k](h), dim=1) - u[k], dim=1)
            logits = e @ T[k][i].t() / CFG["tau0"]
            tgt = torch.arange(i.numel(), device=device)
            loss = loss + (F.cross_entropy(logits, tgt) + F.cross_entropy(logits.t(), tgt)) / 2 / len(model.test_heads)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    for p in model.parameters():
        p.requires_grad_(True)
    pred = Predictor(model, device, u, A.detach())
    if not (POST["on"] if post is None else post):
        return pred
    return PostPredictor(pred, posterior_state(model, unlabeled, x, T, device), POST["w"])


@torch.no_grad()
def _emb(model, x, device, bs=1000):
    """(B, C, T) -> (B, H, D) normalised per-head embeddings of the unadapted trunk, CPU float32."""
    out = []
    for i in range(0, x.size(0), bs):
        h = model.trunk(x[i : i + bs].to(device).float())
        out.append(torch.stack([F.normalize(model.heads[k](h), dim=1) for k in model.test_heads], 1).float().cpu())
    return torch.cat(out)


@torch.no_grad()
def posterior_state(model, unlabeled, x_cal, T_cal, device):
    """Amortised closed-form posterior (bci.research.posterior) from the user's unlabelled and labelled single trials;
    the hypernetwork was meta-trained on the other users' out-of-sample embeddings (scripts/posterior_adapt.py)."""
    from bci.research import posterior as P
    heads = list(model.test_heads)
    H = len(heads)
    net = P.Hyper(3 + 2 * H + len(P.REF_LAMS) * H, H)
    import os, time as _t
    path = f"{POST['nets']}/{'all' if getattr(model, 'heldout_other_dataset', False) else model.heldout_name}.pt"
    for _ in range(240):  # the nets are meta-trained separately (posterior_adapt.py --save-nets): wait up to 2 h
        if os.path.exists(path):
            break
        _t.sleep(30)
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    U = {"tmean": torch.stack([model.tmean[k] for k in heads]).float().cpu()}
    E_unl, E_lab = _emb(model, unlabeled, device), _emb(model, x_cal, device)
    T_lab = torch.stack([T_cal[k] for k in heads], 1).float().cpu()  # (m, H, D) normalised projected targets
    a, lam, w = net(P.features(U, E_unl, E_lab, T_lab, E_unl.size(0), E_lab.size(0), "k1"))
    return P.State(U, E_unl, E_lab, T_lab, a, lam, w)


class PostPredictor:
    """Input-calibrated predictor + w x posterior scores on the unadapted embeddings."""

    def __init__(self, pred, state, w=1.0):
        self.p, self.st, self.w = pred, state, w

    @torch.no_grad()
    def scores(self, q, gallery):
        m = self.p.m
        sim, idx = (F.normalize(gallery, dim=1) @ self.p.C.t()).max(1)
        Tg = torch.stack([F.normalize(m.img_proj[k](self.p.T[k][idx]), dim=1) for k in m.test_heads], 1).float().cpu()
        s_post = self.st.scores(_emb(m, q, q.device), Tg).to(q.device)
        return self.p.scores(q, gallery) + self.w * s_post


@torch.no_grad()
def dump_embeddings(model, held, device, bs=1000):
    """Held-out user's normalised per-head embeddings (before recentring) for offline adaptation studies.
    single (N, R, H, D): every stored viewing of the training images; avg2 (N, R//2, H, D): inputs averaged over
    viewings (0,1), (2,3); avgR (N, H, D): all R viewings averaged; test (200, Rt, H, D) single test viewings;
    test_avg (200, H, D): all test viewings averaged; tgt (N + 200, H, D): normalised projected targets (training
    images, then test images); tmean (H, D). H follows `heads` (model.test_heads order); float16."""
    model.eval()
    heads = list(model.test_heads)

    def emb(x):  # (B, C, T) -> (B, H, D)
        out = []
        for i in range(0, x.size(0), bs):
            h = model.trunk(x[i : i + bs].to(device).float())
            out.append(torch.stack([F.normalize(model.heads[k](h), dim=1) for k in heads], 1).half().cpu())
        return torch.cat(out)

    tr, te = held.train, held.test  # (N, R, C, T), (200, Rt, C, T)
    N, R = tr.shape[:2]
    single = emb(tr.flatten(0, 1)).view(N, R, len(heads), -1)
    avg2 = torch.stack([emb(tr[:, j : j + 2].float().mean(1)) for j in range(0, R - 1, 2)], 1)
    avgR = emb(tr.float().mean(1))
    test = emb(te.flatten(0, 1)).view(te.shape[0], te.shape[1], len(heads), -1)
    test_avg = emb(te.float().mean(1))
    tgt = torch.stack([F.normalize(model.img_proj[k](model.tables[k].to(device)), dim=1).half().cpu() for k in heads], 1)
    tmean = torch.stack([model.tmean[k].half().cpu() for k in heads])
    return {"single": single.numpy(), "avg2": avg2.numpy(), "avgR": avgR.numpy(), "test": test.numpy(),
            "test_avg": test_avg.numpy(), "tgt": tgt.numpy(), "tmean": tmean.numpy(), "heads": np.array(heads)}


ADAPT_VARIANTS = {"nopost": lambda model, unlabeled, calib, device: adapt(model, unlabeled, calib, device, post=False)}


def save_model(model, path):
    """Weights + the per-model statistics adaptation needs; feature tables are reloaded from FEAT_DIR on load."""
    dims = {k: model.img_proj[k].in_features for k in model.img_proj}
    torch.save({"C": model._C, "T": model._T, "dims": dims,
                "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "u": {k: v.cpu() for k, v in model.u.items()}, "tmean": {k: v.cpu() for k, v in model.tmean.items()},
                "test_heads": list(model.test_heads), "cfg": dict(CFG), "post": dict(POST)}, path)


def load_model(path, device):
    d = torch.load(path, map_location="cpu", weights_only=False)  # our own file (contains a CFG dict)
    model = SesameNet(d["C"], d["T"], d["dims"])
    model.load_state_dict(d["state_dict"])
    model = model.to(device).eval()
    model._C, model._T = d["C"], d["T"]
    model.test_heads = tuple(d["test_heads"])
    model.u = {k: v.to(device) for k, v in d["u"].items()}
    model.tmean = {k: v.to(device) for k, v in d["tmean"].items()}
    model.tables = {k: load_table(k) for k in d["dims"]}
    from pathlib import Path
    from bci.adapt.data import load_features
    f = load_features(Path("/workspace/data/bci/things-eeg2-atm/compact"))
    model.clip_table = torch.cat([f.train_img.float(), f.test_img.float()])
    return model
