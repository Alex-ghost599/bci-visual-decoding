# Literature Scan Notes

Scan date: 2026-12-06. These notes are for hypothesis generation only; they are
not experimental evidence for this project.

## Directly relevant work

- **ATM / ATM-S** (arXiv:2403.07721). The reference encoder and the source of the
  baseline. Uses a temporal-spatial encoder aligned to CLIP ViT-H-14 features and
  reports 200-way retrieval.
- **NICE** (arXiv:2308.13234). Contrastive EEG-image alignment; an important
  reference point and an alternative baseline family.
- **MUSE / Mind's Eye** (arXiv:2406.16910). Multimodal similarity-keeping
  contrastive learning; reports 19.3% Top-1 and 48.8% Top-5 on THINGS-EEG2.
- **Brain-to-Image Generation: Reconstructing Visual Stimuli from EEG using GANs**
  (arXiv:2609.22282). A reproducible single-subject baseline that uses a
  concept-disjoint validation split and the official 200-image test set. Its
  protocol framing is close to the course requirements.
- **EEG-EditBench** (arXiv:2607.27857). Probes what visual information supports
  EEG-image retrieval using controlled image edits. Useful for a later
  failure-analysis section, not for optimizing Top-1.

## Ideas relevant to this project

### 1. Aggregation matters because the encoder is nonlinear

The baseline averages EEG repetitions before the encoder. Several retrieval and
test-time-calibration papers operate on embeddings or similarity matrices rather
than raw signals. This motivated E1: compare waveform, embedding, and logit
aggregation with frozen models.

### 2. Test-time calibration and similarity geometry

- **SATTC** (arXiv:2603.20738) uses subject-adaptive whitening and a CSLS-style
  similarity correction for cross-subject EEG-to-image retrieval.
- **SCORE** (arXiv:2608.19134) analyzes subject-specific coordinate directions.
- **GALA** (arXiv:2611.24206) studies gallery-level alignment and unlabeled
  target-subject EEG.

These are attractive later directions, but they are primarily cross-subject and
test-time methods. Any use here must be selected on validation data, not on the
final test set.

### 3. Visual targets are not neutral

- **What Should EEG Be Aligned To?** (arXiv:2611.36960) argues that final-layer
  machine-oriented visual features may be suboptimal and that simpler visual
  descriptors can be surprisingly strong.
- **CORTIVA** (arXiv:2608.01355) fuses complementary visual teachers.
- **NeuroCLIP** (arXiv:2511.09250) adapts CLIP with prompt tuning.

A later branch could compare the provided ViT-H-14 target with a multi-level or
alternative target. This requires recomputing image features for the existing
stimulus images and must keep the same gallery protocol.

### 4. More supervision from the same EEG

- **MindAlign** (arXiv:2605.24523) uses masked reconstruction pretraining followed
  by EEG-image-text contrastive alignment.
- **ProCA** (arXiv:2609.05094) uses progressive contrastive alignment.
- **ViEEG** (arXiv:2505.12408) introduces hierarchical visual neural
  representations and hierarchical contrastive learning.

These suggest self-supervised or multi-positive objectives. They are larger
changes than the current one-factor loop and should come after the
repetition/aggregation studies.

### 5. Subject adaptation is a separate problem

- Source-free subject adaptation (arXiv:2301.08448).
- Subject-adaptive EEG visual recognition (arXiv:2110.13470).
- Inter-subject contrastive learning (arXiv:2202.02901).
- HSTTA (arXiv:2611.34153) and SCORE (arXiv:2608.19134).

Our current baseline is within-subject. A cross-subject claim would require a
leave-one-subject-out protocol and a new baseline, so it is not the first
follow-up.

## Current hypothesis queue

1. **E1:** embedding/logit aggregation vs waveform averaging (running).
2. **E2:** repetition-consistent training, evaluated at r=1/2/5/10/20/80.
3. **E3:** predefined channel subsets, with a validation-side selection rule.
4. **E4:** predefined time windows, after dynamic-token support is tested.
5. **E5:** alternative visual targets or multi-level features, after the current
   one-factor experiments are closed.

## Guardrail

Literature support is not permission to tune on test. Every promoted method needs
a validation-side decision, a pairing shuffle, and a per-subject report.
