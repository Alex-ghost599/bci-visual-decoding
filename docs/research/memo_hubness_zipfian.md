# Memo: hubness correction vs Zipfian whitening (to explore later)

Status: idea, not run. Written 2026-12-17 after the defence deck was finished. Worth revisiting in this
project or in a personalization or recommendation setting, where item frequencies are far from uniform.

## What we have now

- **Hubness correction (known users, +11.75 Top-1, 48.95% → 60.70%).** For each gallery image, take its 50
  most similar EEG embeddings from the training set and subtract their mean similarity from that image's
  score. Images that sit close to many queries are pushed down. This is a local, non-linear, per-candidate
  offset from the CSLS / QB-Norm family, with the training EEG as the bank of reference queries.
- **Per-person recentering** subtracts the person's mean EEG embedding: centering with uniform weights.
- **Whitening instead of recentering** was tried for new users and gave no consistent gain: −0.19 with no
  labels, +0.12 with 300 labels, validation Top-1 (Q&A slide 17; `docs/experiments/autoresearch_log.md`).

## Zipfian whitening

Yokoi, Bao, Kurita and Shimodaira, NeurIPS 2024, [arXiv 2411.00680](https://arxiv.org/abs/2411.00680),
code at cl-tohoku/zipfian-whitening.

- Centre and whiten embeddings with a mean and covariance **weighted by empirical frequency** (Zipfian for
  words), instead of the implicit uniform weighting.
- One global linear transform, fitted once.
- After the transform, an embedding's **norm reflects how informative it is** (rare items get larger
  norms).

## How the two relate

- Both address the same problem: queries are not spread evenly over the space, so some candidates become
  hubs.
- Zipfian whitening fixes the global geometry before comparison. The hubness correction fixes each
  candidate's score afterwards, from the local density of queries around it. A linear transform cannot
  express "this image has a dense crowd of queries", so the overlap should be partial.

## Ideas to test

1. **Post-hoc whitening of the target space (minutes, no retraining).**
   - Fit a shrunk whitening on CLIP block −4 features of the 16,540 training images and apply it to both
     the EEG predictions and the gallery.
   - Compare four settings on known users: neither, whitening only, hubness correction only, both.
   - Question: are the gains additive?
   - Expectation on THINGS: small, because images are uniform, so Zipfian whitening reduces to ordinary
     whitening, and with few samples in 1,280 dimensions it amplifies noisy directions unless strongly
     shrunk.
2. **Norm as a per-trial confidence.**
   - We L2-normalise everything and discard the norm.
   - After a proper whitening, the norm of a trial's EEG embedding may indicate how clean the trial is.
   - Use it to weight trials when averaging, and check the trials-averaging curve (1–80 trials).
3. **Frequency-weighted whitening where frequencies matter.**
   - In deployment (a BCI selecting frequent items, a recommender), items are not equally likely.
     Weighting the whitening by how often each item is queried is exactly the Zipfian argument.
   - Natural testbeds: recommendation (MovieLens, Amazon reviews), where item popularity is heavy-tailed
     and hubness or popularity bias is a known issue. Compare against popularity-debiasing baselines.

## Related open ideas from the same discussion

- Predict a structured per-person adapter and refine it with a few label-free test-time steps, either in
  weight space (variant A: symmetries handled by hand) or in a short latent code (variant B: generator
  learned across people, optionally Lipschitz). See slide 12 and its speaker notes in
  `report/defence/speaker_notes.md`.
- Develop it first where users are plentiful (recommender cold start, personalized language models such as
  LaMP, per-user image generation adapters), then bring it to EEG.
- Label naturalistic recordings offline: when the visual input is recorded (screen capture, or a scene
  camera with eye tracking), image features and VLM labels can be computed afterwards for what the person
  looked at. The open problems are fixation timing and eye-movement artifacts.
