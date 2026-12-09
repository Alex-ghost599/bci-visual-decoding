# Plan B (scale): A Brain-Agnostic Visual Decoder and Its Scaling Laws

> Superseded on 2026-12-09 by `plan.md` (plan v2). Kept for context.

Draft, 2026-12-08. This plan starts once Plan A (`plan_minimal.md`) shows a
positive slope in its subject-count and simulated-prior curves (gates G2/G3).
Resources: dedicated 4×H100 for about 4–6 weeks (≈1.5–3k GPU-h), 1–1.5 TB of
disk, and up to 14 CPUs for preprocessing. Target: NeurIPS 2027 (main track or
Datasets & Benchmarks), with a public model and benchmark.

## Thesis

Visual decoding from non-invasive EEG is limited less by encoder architecture
than by **how little each subject, lab and headset contributes**. A decoder
pre-pre-trained on unlimited simulated brains and meta-trained across every
public visual EEG/MEG dataset can adapt to a new person, a new headset, or a new
lab from a few minutes of data, with no gradient steps. Its accuracy then
follows predictable scaling laws in subjects, trials, simulated subjects and
montage diversity.

## Data (see `dataset_inventory.md`)

| Tier | Sources | Scale | Disk (compact) |
|---|---|---|---|
| Labelled static images | THINGS-EEG2, THINGS-EEG1, Alljoined-1.6M, MSS, NOD-EEG, EEG-ImageNet (stage 2 only), Alljoined-1, Kaneshiro, small CC0 object sets | ~215 subjects (~700 with the small sets), ~5.1 M trials, ~130 k images, ≥5 vendors | ~300–450 GB |
| Cross-modal | THINGS-MEG, NOD-MEG, Active Visual Semantics MEG | ~39 subjects, ~185 k trials | ~100 GB (epoched) |
| Video EEG | AVMoments-EEG, EMD, SEED-DV | 36 subjects, ~182 k clips | ~60 GB (epoched) |
| Unlabelled (self-supervised) | EEGDash v0 subset, HBN movies (100 Hz release) | 1–3 k h selected for montage diversity | ~200–400 GB |
| Simulated | Generated on the fly | Unbounded (10⁴–10⁵ simulated subjects) | ~0 |

Raw downloads are transient: fetch, convert to compact float16 epochs, verify,
delete. Excluded or quarantined:

- **EEG-CVPR40**, because of its block-design confound.
- **Blocked datasets** (MSS RSVP streams, SEED-DV, EEG-ImageNet stage 1) are
  split by block or session only.
- **A global leakage registry** of images, concepts and subjects is shared by
  every evaluation split.

## Model

- **Montage-agnostic tokenizer:** one token per electrode × time patch, with a
  3D electrode-position embedding, resampled to a common rate. The same weights
  handle 4–128 channels. Initialised from the public REVE-base weights where
  helpful, otherwise trained from scratch. Both are compared.
- **Subject inference without subject IDs:**
  - an in-context set encoder over the new subject's (EEG, image) pairs, or over
    unlabelled EEG only; the 2604.08537 idea extended to EEG;
  - optionally followed by a PrimeTTT-style polish: K masked-EEG steps from a
    hypernetwork warm start.
- **Multiple visual targets:** heads for CLIP ViT-H-14 (course), DINOv2-giant
  (NeurIPS challenge), SigLIP2 and an intermediate-layer target. The research
  question is which target the brain-agnostic decoder can reach.

## Training curriculum

1. **Simulation pre-pre-training.** Simulated subjects come from forward models
   with randomised head geometry, conductivity, electrode positions and
   montages, plus cortical sources driven by image features through random
   low-rank encoders with ERP-like temporal kernels, plus realistic noise (1/f,
   alpha, eye, muscle, line). Each simulated subject is an in-context task.
   - *Variant:* sources driven by a pretrained fMRI/MEG encoding model instead
     of random encoders, which gives a more brain-like prior.
2. **Self-supervised pretraining** on unlabelled real EEG: masked
   reconstruction and contrastive objectives across montages.
3. **Real meta-training.** Episodes are (subject × session × headset). Context
   sizes are sampled from 0 to the full set. Both labelled and label-free
   contexts are used.
4. **Light per-benchmark readout,** where a protocol requires it. The main
   results are zero-gradient.

## Scaling studies (the core figures)

- **Real subjects:** 10 → 30 → 80 → 215. **Trials per subject:** 10% → 100%.
- **Simulated subjects:** 0 → 10³ → 10⁴ → 10⁵, and the simulated:real mixing
  ratio.
- **Montage and vendor diversity** at a fixed trial budget: does diversity beat
  volume?
- **Model size:** ~10 M → 100 M → 300 M parameters.
- **Context size k at test time:** accuracy of a new subject vs. minutes of
  their data, labelled vs. unlabelled. This is the deployment curve.
- **Fitted power laws:** extrapolate how much public data is needed to reach
  within-subject performance zero-shot.

## Evaluation suite (frozen protocols; raw / inductive / transductive reported separately)

| Benchmark | Shift tested |
|---|---|
| THINGS-EEG2 200-way, within-subject and LOSO | Course protocol; comparability with the literature |
| Alljoined-1.6M new subjects | New headset (consumer) with the same images |
| NeurIPS 2026 Track 1 public proxy (held-out subjects × held-out images, DINOv2 target, competition metric) | Challenge setting; the sealed set is private |
| Held-out datasets: NOD-EEG and EEG-ImageNet removed entirely from training | New lab, new images, new hardware |
| THINGS-MEG (optional) | New modality via the shared tokenizer |
| Video: EMD or AVMoments | Images → video transfer |

Every published state-of-the-art method we can run is re-evaluated under the
same frozen splits. This makes the benchmark a contribution in its own right.

## Compute and storage budget

| Item | Estimate |
|---|---|
| Preprocessing (MNE, CPU) | ~2–4 days at ≤ 14 CPUs; resumable per dataset |
| Simulation | On GPU during training; lead fields precomputed once per montage family |
| Pretraining + meta-training | 1–2 k H100-h for the largest model; scaling sweeps ~1 k H100-h |
| Disk | 1–1.5 TB peak (compact store plus one rolling checkpoint per job) |

## Milestones

| Week | Milestone |
|---|---|
| 1–2 | Data layer (fetchers, converters, leakage registry, montage database) and simulator v1 validated against real ERP statistics (spectra, spatial covariance, noise ceiling) |
| 2–3 | Tokenizer and self-supervised pretraining; first in-context meta-training on 80 real subjects (the core three datasets) |
| 3–5 | Full pool; scaling sweeps; evaluation suite frozen before the large runs |
| 5–6 | Ablations, comparisons with state of the art under one protocol, paper, model and benchmark release |

## Risks and mitigations

| Risk | Mitigation |
|---|---|
| Simulation is too far from real EEG | Validate the simulator on real statistics; use the fMRI/MEG-encoder variant; treat the simulated fraction as a scaling axis, not an assumption |
| Montage harmonisation hurts | Position embeddings plus per-dataset ablation; fall back to a shared 32-channel subset |
| Labs differ systematically (preprocessing, paradigms) | One shared preprocessing chain; dataset-held-out evaluation measures the gap honestly |
| Licences (Alljoined CC-BY-NC-ND, signed agreements) | Research use only; release code and weights, not derived data, where licences forbid it |
| Compute contention on the shared box | Resumable jobs, rolling checkpoints, and staged scaling (small sweeps first) |

## Beyond this plan

- Partner with headset or data groups (e.g. Alljoined) to add **new subjects
  per session at low cost**. The deployment curve says how much each new
  subject is worth.
- Extend the same decoder to the other course tracks (motor imagery, emotion),
  where the new-subject calibration problem is identical.
