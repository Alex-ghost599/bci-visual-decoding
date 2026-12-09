# Plan A (minimal): Show the Potential of Learned New-Subject Adaptation

> Superseded on 2026-12-09 by `plan.md` (plan v2). Kept for context.

Draft, 2026-12-08. Scope: about 4 weeks, GPUs shared with other jobs, under
60 GB of disk. Goal: show, under the course's strict protocol, that a decoder
can be **taught to adapt to a new brain** (new subject, then a new headset)
from unlabelled EEG or a handful of labelled trials, and that a simulated-subject
prior helps when real subjects are scarce. This plan is both the course research
result and the evidence needed to justify Plan B (`plan_scale.md`).

## Question

> With the gallery, images and training budget fixed, how much of the gap
> between a zero-shot new subject and a fully trained within-subject decoder can
> be closed with (a) no labels, (b) k labelled trials, and does meta-learning the
> adaptation close more of it than plain fine-tuning or plain test-time training?

This is the brief's own framing: cross-subject generalisation (p. 20) and
calibration-data curves (p. 13). Held-out unit: the subject (p. 6).

## Data (about 60 GB in total)

| Dataset | Role | Disk |
|---|---|---|
| THINGS-EEG2 (10 subjects, 63 ch) | Main: leave-one-subject-out (LOSO) folds, all method development | 26 GB compact (fetched) |
| Alljoined-1.6M (20 subjects, Emotiv 32 ch, **same images**) | Cross-headset test: new subject **and** new device on identical stimuli | 7.7 GB raw, ~15 GB compact |
| Simulated subjects | Pre-pre-training prior; generated on the fly | ~0 |
| *Optional:* THINGS-EEG1 (50 subjects) | Only if gate G2 passes and more real subjects are needed | +44 GB raw, ~20 GB compact |

**Leakage rule.** Alljoined-1.6M and THINGS-EEG1 contain the THINGS-EEG2 test
images or concepts. Every source excludes the 200 test images and concepts from
training and meta-training. Alljoined test numbers are reported on its own test
split.

## Experiments

| ID | What | Changes vs. reference | Compute |
|---|---|---|---|
| **D1** (running) | Masked-EEG TTT alignment: gradient cosine ρ and transfer slope β between the masked loss and the retrieval loss; plain TTT vs. a wrong-subject control vs. an oracle adapter | Adapter update rule only | ~1 GPU-h/fold |
| **A1** | LOSO reference and calibration curve: zero-shot, then adapter or full fine-tuning with k ∈ {0, 50, 200, 1000, all} labelled images of the new subject | Number of new-subject labels | ~10 GPU-h |
| **A2** | **PrimeTTT-EEG**: (1) oracle adapters per training subject and session (9 × 4 = 36 tasks); (2) a set-encoder hypernetwork predicts the adapter from unlabelled EEG; (3) MAML through K masked-reconstruction steps (second order; the model is small) | Adapter initialisation + coupling | ~20 GPU-h |
| **A2-abl** | Warm start only; plain TTT only; first-order vs. second-order; K ∈ {4, 8, 16}; set size | One factor each | ~15 GPU-h |
| **A3** | Simulated-subject prior: pre-pre-train the trunk and hypernetwork on simulated subjects (fsaverage forward model, random head and montage perturbations, image-feature-driven cortical sources with ERP kernels, 1/f + alpha + artifact noise), then run A2 with 3, 6 or 9 real meta-training subjects | Prior on or off × number of real subjects | ~25 GPU-h |
| **A4** | In-context variant (2604.08537-style): a context of (EEG, image) pairs from the new subject → decoder with no gradient steps; compared with A2 at an equal number of labels | Adaptation mechanism | ~25 GPU-h |
| **A5** | Cross-headset: the A2/A4 models adapt to Alljoined-1.6M subjects (32 Emotiv channels mapped by electrode position; the adapter maps 32 → model space) | Device | ~15 GPU-h |

Total is roughly 120 GPU-hours, which fits on GPUs shared with the AdaClip runs.

## Controls and reporting (as in `docs/research/goal.md`)

- Selection is done on validation concepts of the training subjects. The
  held-out subject's validation folds are used for the curves. Test is
  evaluated once per promoted method.
- Pairing-shuffle and wrong-subject controls in every table.
- Per-subject results, mean ± SD over the 10 LOSO folds, and 3 seeds for the
  final rows.
- Inductive only: adaptation reads only the new subject's own EEG. Any
  transductive use of the gallery is labelled and reported separately.

## Gates

| Gate | When | Pass | If it fails |
|---|---|---|---|
| G1 | End of D1 (day 1–2) | Plain TTT has ρ, β ≈ 0 (the expected problem) **or** already helps | Either outcome is informative; continue |
| G2 | End of A2 (week 2) | Meta-learning raises β clearly (e.g. > 0.3) **and** zero-label Top-1 on a new subject beats zero-shot by ≥ 3 points on validation | Drop TTT; move effort to A4 (in-context needs no aligned proxy) |
| G3 | End of A3 (week 3) | The simulated prior improves A2 or A4 with 3–6 real subjects | Report it as a negative result; Plan B then needs a better simulator before scaling |
| G4 | End of A5 | Gains hold on Alljoined's new headset | Plan B emphasises montage-agnostic pretraining |

## Timeline (from 2026-12-08)

- **Week 1:** D1 (all folds) and A1. Write the Alljoined fetcher and converter. Write the simulator.
- **Week 2:** A2 and its ablations. Decide G2.
- **Week 3:** A3 and A4. Fetch Alljoined. A5.
- **Week 4:** Final seeds, test evaluation once, figures, course report section, and the paper draft (IJCAI-27 if the deadline holds, early January).

## Deliverables

- **Course:** the A1 calibration curve plus the A2 comparison, with controls, as
  the research check. Alex's within-subject T2e2 remains the baseline section.
- **Paper (short):** "Learning to adapt to a new brain: meta-learned test-time
  training and in-context decoding for EEG visual retrieval". Built around the
  ρ/β mechanism figure, LOSO calibration curves, cross-headset transfer, and the
  simulated-prior sample-efficiency curve.
- **Go/no-go evidence for Plan B:** the slope of performance against the number
  of real subjects (3 → 6 → 9) with and without the simulated prior. That slope
  is the argument for scaling.
