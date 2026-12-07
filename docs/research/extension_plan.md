# Extension Plan: Learning to Adapt to a New Brain

Draft, 2026-12-07. This is a proposal for discussion with the team, not a record of
results. It extends the course work without changing the baseline protocol in
`docs/research/goal.md`: no epoch or method selection on test, one change per
comparison, a pairing-shuffle control, per-subject reporting.

## Why this direction

- **Course fit.** The brief's worked research question (p. 20) is whether
  **cross-subject** performance holds under a reduced input. The motor-imagery
  track asks how much calibration data is needed (0 / few / many labelled
  trials, p. 13). Page 6 ties every generalisation claim to the unit held out.
  New-subject adaptation with a calibration curve answers the brief's own
  favourite question.
- **Field fit.** The NeurIPS 2026 EEG/EMG Foundation Challenge (Track 1, closed
  2026-11-21) tested new subjects, new images, and a consumer 32-channel
  headset. The top sealed Top-5 was 0.14%, so cross-subject transfer is the open
  problem. Within-subject THINGS-EEG2 is crowded: 2026 preprints claim 54–95%
  Top-1 under heterogeneous protocols.
- **Method fit.** Two recent ideas carry over to EEG:
  - PrimeTTT (EMNLP 2026, aclanthology 2026.emnlp-main.271) meta-learns the
    starting point of test-time training.
  - In-context cross-subject decoding (arXiv 2604.08537, fMRI) adapts to a new
    subject without fine-tuning.

## Tiers

| Tier | What | Risk | Output |
|---|---|---|---|
| 0 | Leave-one-subject-out (LOSO) retrieval on THINGS-EEG2 with a calibration curve. Compare 0 / k labelled trials across fine-tuning, plain masked-EEG TTT, and PrimeTTT-EEG. Add the proxy–target alignment diagnostic (below). | Low | Course research check |
| 1 | PrimeTTT-EEG meta-trained on pooled real subjects (THINGS-EEG1/2, Alljoined-1.6M, MSS, NOD, ...). Evaluate on new subject, new session, and new headset. | Medium | Hedge paper |
| 2 | In-context EEG decoder (2604.08537 adapted to EEG), pre-pre-trained on simulated subjects: random head models, electrode layouts, and source/stimulus encoders, projected through lead fields. Adapts with zero gradient steps. | High | Headline result |

### PrimeTTT-EEG mapping

| PrimeTTT (LLM) | EEG |
|---|---|
| Prompt | New subject, session or headset: a set of unlabelled EEG trials |
| Inner loss: prompt-masked NTP | Masked EEG reconstruction (channel and time patches) on that subject's unlabelled trials |
| Outer loss: answer NTP | Contrastive retrieval loss on that subject's held-out labelled trials |
| Hypernetwork: prompt → LoRA | Set encoder over the subject's EEG → subject adapter |
| Stage-1 oracle adapters | Per-subject adapters fitted with labels; J1's per-subject adapters fill this role |

Inductive by construction: adaptation reads only the new subject's own
unlabelled EEG, never gallery images or other test queries.

### First go/no-go experiment (about one day)

PrimeTTT's central diagnostic, applied to EEG:

- The gradient cosine ρ between the masked-reconstruction loss and the retrieval
  loss.
- The transfer slope β: retrieval-loss decrease per unit of masked-loss decrease
  along K inner steps.

Plain TTT should show β≈0, because masked reconstruction is dominated by alpha
activity and artifacts. If meta-training raises β, that is the mechanism result.
If β stays ≈0, stop Tier 1 and put the effort into Tier 2.

## Data

See `docs/research/dataset_inventory.md`. The core pool is THINGS-EEG2, THINGS-EEG1
and Alljoined-1.6M: about 3.8 M trials, 80 subjects, three recording rigs, and
identical THINGS images across consumer and research headsets. Extensions are
MSS (32 subjects, 122 ch), NOD-EEG, EEG-ImageNet and video EEG. Unlabelled
corpora (HBN, EEGDash) are for self-supervised pretraining.

**Leakage rules for any evaluation on the THINGS-EEG2 test set:**

- Alljoined-1.6M uses the **same 16,740 images, including the same 200 test
  images**. THINGS-EEG1, THINGS-MEG and THINGS-fMRI cover all 1,854 concepts.
- Exclude the 200 test images and the 200 test concepts from every pretraining
  and meta-training source. Record the exclusion list in the config.
- Datasets with blocked or class-grouped presentation (EEG-CVPR40, EEG-ImageNet
  stage 1, SEED-DV, MSS streams) must be split by block, sequence or session.
  Otherwise slow drift inflates decoding.

## Compute

The local 4×H100 box becomes available once its current jobs finish.
Preprocessing, data download (at most 3 concurrent downloads through the VPN)
and code can proceed in the meantime. The full 10-subject course runs remain
under the existing protocol.

## Open decisions

- Paper venue and timeline: IJCAI-27 (deadline unconfirmed, around early January
  2027) or a later venue.
- Common input space across rigs: channel-position embeddings, or a fixed
  shared montage.
- Image target: CLIP ViT-H (course baseline) versus DINOv2-giant (competition),
  or both.
