# Step 4--5: Visual Teachers and CORTIVA Screen

## Environment and offline assets

The ACP worker has no external network. The following were prepared outside it
and stored on AFS:

- `open-clip-torch==4.2.2`, `timm==1.0.31`, `ftfy`, `wcwidth` and dependencies
  under `/data/afs/250010140/bci/vendor/vision/`; the ACP runs use
  `PYTHONPATH=$BCI_ROOT/vendor/vision:src` and `HF_HUB_OFFLINE=1`.
- CLIP ViT-H-14 weights (`laion2b_s32b_b79k`) at
  `/data/afs/250010140/bci/weights/vision/clip_vit_h14.bin`.
- DINOv2 ViT-B/14 timm weights at
  `/data/afs/250010140/bci/weights/vision/dino_vitb14.pth`.

No ACP worker downloaded a model or package.

## Image extraction and ordering audit

`images_set.tar.gz` was kept unchanged. It was extracted with
`tar --no-same-owner` to `images/`; the original archive and `SHA256SUMS` are
untouched. The extraction contains:

- 16,540 training JPGs across 1,654 concept directories;
- 200 test JPGs across 200 concept directories;
- `image_metadata.npy`, which defines the exact file order.

The loader uses `image_metadata.npy` directly, not directory enumeration. For a
64-image CLIP audit, the nearest official feature index was correct for
**64/64** images (100% order match). The cosine audit against the official
ViT-H-14 features was:

| CLIP preprocessing | Mean cosine | Min | Max | Fraction > 0.99 |
| --- | ---: | ---: | ---: | ---: |
| validation transform (resize 224 + center crop) | 0.9813 | 0.9432 | 0.9977 | 0.297 |
| training transform (RandomResizedCrop 0.9--1.0) | 0.9778 | 0.9433 | 0.9944 | 0.078 |

**The > 0.99 threshold was not met.** The nearest-neighbour audit shows that the
image ordering is correct; the residual difference is consistent with the
upstream release using a stochastic `RandomResizedCrop` training transform whose
random state is not published. Because the threshold is a hard gate in the
request, Teacher A uses the official released CLIP features directly; no claim
is made that the JPG re-extraction is bit-exact. Teacher B/C features are aligned
to the same metadata order, but their own no-reference extraction cannot prove
the same > 0.99 property.

Feature files and SHA256:

```text
be4586d...  features_dinov2_train.pt      (16540, 768)
ccd40ee...  features_dinov2_test.pt       (200, 768)
4204539...  features_clip_blur_train.pt   (16540, 3, 1024)
5e5a444...  images_set.tar.gz             (unchanged)
```

All features are L2-normalized.

## Teachers

- **Teacher A**: official CLIP ViT-H-14 image features plus the CLIP text
  features; J1 is the full-10 reference.
- **Teacher B**: DINOv2 ViT-B/14 CLS feature (768-d), image-only contrastive
  target. The EEG model has a 768-d output head.
- **Teacher C**: CLIP ViT-H-14 features of training images blurred with Gaussian
  radii `{1.5, 4.0, 8.0}`; one blur level is sampled per training item. The
  validation and test galleries are the clear official CLIP features, so no
  blurred test gallery is used.

Teacher D (middle-layer features) was not run; the remaining experiments did not
justify the extra extraction and training cost.

## Exp-V1 sub-08 screen

The screen uses the T2e2 recipe, the same sub-08 10-fold protocol, and image-only
loss for B/C (A keeps the J1 text+image objective). It is a screen, not a
full-10 claim.

| Teacher | Val 10-fold | Test 200-way | Decision |
| --- | ---: | ---: | --- |
| A: J1 / official CLIP | 31.65 / 64.15 (J1 sub-08) | 51.50 / 79.00 | Reference |
| B: DINOv2 ViT-B/14 | 20.20 / 47.55 | 27.50 / 54.50 | Negative; no full-10 |
| C: blurred CLIP | 31.05 / 65.25 | 47.50 / 78.00 | Negative vs A; no full-10 |

T2e2's sub-08 reference is 32.35 / 66.45 validation and 50.50 / 80.50 test.
Neither B nor C beats the reference validation. Per the pre-set screen rule, a
teacher that does not beat the reference on sub-08 validation is not promoted to
a full-10 J1 run.

## CORTIVA fusion

The candidate-score fusion was **not run** because no complementary teacher
survived the single-teacher screen, and fusing a weak DINOv2 route or a
non-improving blurred route would not have a validation-selected weight that is
independent of the test set. No fused result is claimed.

This is an incomplete part of Step 5, not a negative result for CORTIVA itself.
A valid fusion experiment requires full-10 teacher models first.

## Artifacts

- `runs/v1-dinov2-sub08/`
- `runs/v1-blur-sub08/`
- `runs/dino-smoke/`, `runs/clip-audit-sample/`, `runs/clip-audit-train/`
- `runs/clip-variants/`
- AFS `data/things-eeg2/features_{dinov2,clip_blur}_*.pt`
