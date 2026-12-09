# Public neural datasets of humans viewing visual stimuli, for pooled EEG→image-embedding pretraining

Compiled 2026-12-07. Sources are primary wherever possible: OpenNeuro dataset_description/README/GraphQL, NEMAR READMEs (github.com/nemarDatasets), papers on arXiv, PMC and Nature, OSF, Zenodo, and the NeurIPS 2026 competition repo.
- **(unv)** means I could not confirm the value from a primary source.
- "Trials" means single stimulus presentations (epochs).
- Licences are as stated on the hosting page.

---

## 0. Reference points: the NeurIPS 2026 EEG/EMG Foundation Challenge (Track 1) and NeuralBench

**Track 1, EEG-to-Image** (neural-interfaces26.github.io; github.com/neural-interfaces26/2026-competition `tracks/image_decoding`)

| Item | Detail |
|---|---|
| Public training sets | Four benchmark selectors: `gifford2022large` (THINGS-EEG2, default and baseline), `grootswagers2022human` (THINGS-EEG1), `xu2024alljoined` (Alljoined-1), `xu2025alljoined` (Alljoined-1.6M, "closest public match"). The FAQ says no other public Track 1 data will be released. |
| Sealed / private evaluation | "Alljoined evaluation cohort 2026": 11 new participants and new images, 32-channel Emotiv (Alljoined-1.6M montage), 256 Hz. Raw EEG, images, cohort metadata and gallery stay private. **Not released.** |
| Task contract | Epochs −0.2 to +0.8 s around image onset, resampled to 120 Hz, NeuralBench filtering, robust scaling and clipping. Input `(B, 32, 120)`. Output is a 1536-d DINOv2-giant embedding (mean token over the 2/3-depth layer). Ranking is subject-aggregated top-5 retrieval, averaging over repeats before ranking. |
| Status | Sealed deadline was 2026-11-21. Winners at the NeurIPS Brain & Body workshop, Dec 11–12. |
| Allowed extra data | The participant guide points to EEGDash (700+ EEG corpora) for broader pretraining. |

**NeuralBench (facebookresearch/neuroai v0.4)**

| Task | Data | Target |
|---|---|---|
| `eeg/image` | Gifford2022Large, plus overlays grootswagers2022human, xu2024alljoined, xu2025alljoined | DINOv2-giant |
| `eeg/video` | Liu2024 SEED-DV | V-JEPA2 (vitg-fpc64-256) features; leave-concepts-out split |
| `meg/image` | Hebart2023ThingsMeg | |
| `fmri/image` | Allen2022 NSD, Hebart2023 THINGS-fMRI | |
| `eeg/audiovisual_stimulus` | MNE sample | Toy task |

NeuralFetch also has readers for HBN (Shirazi2024Hbn) and TUH EEG.

---

## 1. Main table: EEG, sorted by estimated usefulness

Usefulness is roughly total trials × variability across subjects, hardware and stimuli, adjusted for confounds and access.

| # | Dataset (link) | Year | Subj | Channels / hardware | fs | Stimuli (source) | Unique stimuli | Trials (total; per subj) | Reps / stimulus | Paradigm | THINGS overlap | Licence / access | Size | Caveats |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **Alljoined-1.6M**: [NEMAR nm000134](https://nemar.org/dataset/nm000134), [arXiv 2508.18571](https://arxiv.org/abs/2508.18571), HF Alljoined/Alljoined-1.6M | 2025 (NEMAR v1.0.3, 2026) | 20 (ages 23–63) | 32 ch Emotiv FLEX2, gel, wireless; occipital-weighted 10-20 | 256 Hz | THINGS images, **the same set as THINGS-EEG2** | 16,740 | **≈1.67 M**; 83,520/subj | train 4–5, test 80 | RSVP 5 Hz (100 ms on, 100 ms off); oddball (Woody); 4 sessions × 19 runs | **Identical images to THINGS-EEG2** (test IDs 16540–16739) | CC-BY-NC-ND-4.0 plus Alljoined terms; open download (set `ALLJOINED_ACCEPT_LICENCE=1` in NeuralFetch) | 7.7 GB, ~130 h | Consumer SNR. 16-bit EDF. Firmware notch. sub-08 has an extra `ses-02old`. The README lists only `stim_test` events, but events.tsv also carries `stim_train` with `stim_file` (I checked). Same montage as the sealed set. Licence is non-commercial and no-derivatives. |
| 2 | **THINGS-EEG1** (Grootswagers 2022): [OpenNeuro ds003825](https://openneuro.org/datasets/ds003825), [Sci Data](https://doi.org/10.1038/s41597-021-01102-7) | 2022 | 50 | 64 el BrainVision actiCHamp, 10-10, ref Cz; the competition table says "63/128" (some subjects 128 ch, unv) | 1000 Hz | THINGS, all 1,854 concepts × first 12 exemplars | 22,248 + 200 validation | **≈1.31 M**; 26,248/subj | main ×1; 200 validation ×12 | RSVP 10 Hz (50 ms on, 50 ms off); 84 sequences; 1 h; colour-change fixation task | Yes, all concepts | **CC0**, open | 44 GB | Forward/backward masking at 10 Hz. No EOG. sub-1 and sub-6 have no validation block. Covers **all** concepts, so it contains THINGS-EEG2's 200 test concepts (see §2). |
| 3 | **THINGS-EEG2** (Gifford 2022): [OSF 3jk45](https://osf.io/3jk45/), [NEMAR nm000232](https://nemar.org/dataset/nm000232), [NeuroImage](https://doi.org/10.1016/j.neuroimage.2022.119754) | 2022 | 10 | 64 EASYCAP + actiCHamp, 10-10, ref Fz (63 stored) | 1000 Hz | THINGS: 1,654 train concepts × 10, plus 200 disjoint test concepts × 1 | 16,740 | **821,600**; 82,160/subj | train 4, test 80 | RSVP 5 Hz (100 ms on, SOA 200 ms), 20-image sequences; 4 sessions; resting EEG included | Yes | NEMAR mirror CC-BY 4.0; OSF open | 59 GB | Few subjects. It is the standard benchmark, so keep its test split clean. |
| 4 | **MSS** (Xue 2025; ResearchGate 390947609): [OpenNeuro ds005589](https://openneuro.org/datasets/ds005589), [Sci Data](https://doi.org/10.1038/s41597-025-04843-x) | 2025 | 32 (28 M) | 128 ch Neuroscan Quik-Cap / SynAmps2-RT / Neuvo, 122 EEG used | 1000 Hz | PASCAL VOC + ImageNet, 20 classes × 500 | 10,000 | **≈840 k** (≈800 k RSVP + 40 k slow); 1–5 sessions/subj (100 in total) | Cross-session repeats (schedule in derivatives, unv) | Per session 4 RSVP runs (5 Hz, 100/100 ms) + 4 slow runs (1 s + class click) | Concept-level (VOC classes) | **CC0**, open | ~504 GB (302 raw .cdt + 202 npy) | **RSVP sequences are class-blocked**, so split by sequence, run or session. Unbalanced sessions per subject. |
| 5 | **EEG-ImageNet / CrossPT-EEG**: [arXiv 2406.07151](https://arxiv.org/abs/2406.07151), [GitHub](https://github.com/Promise-Z5Q2SQ/EEG-ImageNet-Dataset), HF PromiseZ5Q2SQ/EEG-ImageNet | 2024 | 16 | 62 ch Neuroscan Quik-Cap + NuAmps | 1000 Hz | ImageNet-21k, 80 classes (40 coarse = Spampinato's 40, 40 fine) | 4,000 | **87,850**; ~4,000/session, 22 sessions | 1 per session (Stage-2 subjects: 2) | 500 ms images back-to-back after a category cue | Concept-level | HF card CC-BY-4.0, code MIT; open | ~15 GB | **Stage 1 is block design (50 same-class images in a row): Spampinato-type confound.** Only 0–500 ms epochs, no raw. `.pth` pickles: load with `weights_only=True`. Images not redistributed. |
| 6 | **NOD-EEG** (Zhang 2025): [OpenNeuro ds005811](https://openneuro.org/datasets/ds005811), [Sci Data](https://doi.org/10.1038/s41597-025-05174-7) | 2025 | 19 | 64 ch Neuroscan SynAmps2 | 500 Hz | ImageNet-1k | **56,000** (all unique) | 56,000 | 1 | Slow ER: 800 ms + 700±200 ms; animacy task | Partial (ImageNet synsets) | **CC0**; images included | 17.4 GB | No repeats, so no averaging. Same people and images as NOD-MEG/fMRI. |
| 7 | **AVMoments-EEG** (video): [Zenodo 22227356](https://doi.org/10.5281/zenodo.22227356), bioRxiv 2026.09.17.751663 | 2026 | 10 | 61 + M1/M2 + EOG, ANT eego | 1000 Hz | Audiovisual Moments-in-Time, 3 s clips, 16 event classes | 960 | **103,680**; 10,368/subj | train 3; test 40 × 3 conditions | 3 s clips over 8 sessions; free viewing; AV-scramble conditions | Low | CC-BY-4.0; **videos on request** | 156 GB | Audio-driven. 19 zero-filled placeholder trials. Descriptor not yet published. |
| 8 | **EEG Moments Dataset (EMD)** (video): [OpenNeuro ds008257](https://openneuro.org/datasets/ds008257), [Sci Data 2026](https://doi.org/10.1038/s41597-026-08751-6) | 2026 | 6 | 128 actiCHamp Plus (127 + Fz ref); EyeLink | 1000 Hz | BOLD Moments / Memento10k, 3 s videos with audio | 1,102 | **≈50.7 k**; 8,448/subj | train 6, test 24 | 1 s blank, 3 s video; 8 sessions; catch label task | **Yes**: 15 THINGS-concept labels per video | EEG CC0; videos under BMD terms-of-use password | 178 GB | Few subjects. Small 5° stimuli. Matched fMRI exists (BMD). |
| 9 | **EEGFaceSem**: [arXiv 2611.10781](https://arxiv.org/abs/2611.10781), HF yefllower/EEGFaceSem | 2026 (NeurIPS D&B) | 30 | 32 ch (hardware unv) | 1000 Hz | GAN faces (CelebA PGAN) with 512-d latents | unv | **67,200** (64,124 clean); 2,240/subj | unv | RSVP 2 Hz, attend-to-attribute (P300 target/non-target) | None | CC-BY-4.0 | 26 GB | Faces only. Target effects dominate. |
| 10 | **SEED-DV** (video, EEG2Video): [BCMI](https://bcmi.sjtu.edu.cn/home/eeg2video/), NeurIPS 2024 | 2024 | 20 | 62 ch (NeuroScan, unv) | 200 Hz release (recorded 1000, unv) | 2 s natural video clips, 40 concepts / 9 super-classes | 1,400 | **28,000**; 1,400/subj | 1 | Concept cue, then 5 same-concept clips back-to-back; 7 blocks | Partial (concept) | **Signed licence + application** (institutional) | unv | Same-concept clips back-to-back (block confound). No repeats. NeuralBench `eeg/video`. |
| 11 | **Kaneshiro 2015**: [NEMAR nm000263](https://nemar.org/dataset/nm000263), [Stanford SDR](http://purl.stanford.edu/bq914sc3730) | 2015 | 10 | 124 ch EGI HydroCel | 62.5 Hz (preprocessed only) | 6 categories × 12 photos | 72 | 51,840; 5,184/subj | 72 | 500 ms on, 750 ms ISI | Concept-level | CC-BY 3.0; open (also in MOABB) | ~3.4 GB | Downsampled, so only ≤31 Hz content. Very low stimulus diversity. |
| 12 | **Alljoined-1**: [NEMAR nm000133](https://nemar.org/dataset/nm000133), [arXiv 2404.05553](https://arxiv.org/abs/2404.05553), OSF kqgs8 | 2024 | 8 | 64 ch BioSemi ActiveTwo | 512 Hz | NSD shared1000 (first 960), COCO, 425² crops | 960 released | **46,080** (13 sessions) | ~4 per session | 300 ms on, 300 ms off + 0–50 ms jitter; repeat-detection oddball | Low | CC-BY-NC-ND-4.0 plus Alljoined terms | 4.4 GB | The planned 9k per-subject unique images were **not** released. Same images as NSD/AVS (MEG) shared set. |
| 13 | **EEG-3D / Neuro-3D**: [arXiv 2411.12248](https://arxiv.org/abs/2411.12248), HF guozq21/neuro-3D | 2025 (CVPR) | 12 | 64 EASYCAP, active | 1000 Hz (released preprocessed: 250 Hz images, 100 Hz video) | Objaverse 3D objects, 72 categories × 10; static view + 6 s rotating video | 720 objects | ~1,728 blocks/subj; ~41 k static 0.5 s epochs (derived) | train 2, test 4 | 0.5 s static, 6 s video, 0.5 s static | Partial (category, unv) | **No licence stated**; open download | 14.5 GB | No raw data. Rendered objects, not photos. |
| 14 | **HBN-EEG movies**: OpenNeuro [ds005505](https://openneuro.org/datasets/ds005505)…ds005516 (R1–R11) | 2024–25 | ~2,600 with movies (3,122 total; ages 5–21) | 128 EGI HydroCel (129 incl. Cz) | 500 Hz | 4 movies (Despicable Me, Diary of a Wimpy Kid, Fun with Fractals, The Present) | 4 (~11 min total) | **~470 h** continuous (estimate; ~411 h in R1–R10) | 1 | Passive continuous viewing | None | CC-BY-SA-4.0, open (NC release CC-BY-NC-SA) | ~2 TB raw (100 Hz challenge BDF far smaller) | Children, many artefacts. Almost no stimulus diversity. Very good for subject diversity and SSL. Used by the NeurIPS 2025 EEG challenge. |
| 15 | **Spampinato "EEG-CVPR40"** (ImageNet-EEG): [GitHub perceivelab](https://github.com/perceivelab/eeg_visual_classification) | 2017 | 6 | 128 ch (actiCAP / BrainVision, unv) | 1000 Hz | ImageNet, 40 classes × 50 | 2,000 | 11,964 | 1 | **Block design**: 50 same-class images × 0.5 s, 10 s blank between classes | Concept-level | No licence stated; Google Drive | 1.7–5 GB | **Known confound.** Li et al. (TPAMI 2021, "Perils and pitfalls of block design") showed decoding is driven by slow within-block temporal correlation and falls to chance with rapid-event designs. The Palazzo rebuttal (arXiv 2012.03849) disputes this. **Exclude, or use only with cross-block/session splits.** |
| 16 | **Ahmed et al. 2021** (randomised re-recording of the 40 classes): [IEEE DataPort 3670](https://ieee-dataport.org/node/3670), [arXiv 2004.06046](https://arxiv.org/abs/2004.06046) | 2021 | **1** | 96 ch BioSemi ActiveTwo | 4096 Hz | ImageNet, 40 classes × 1,000 | 40,000 | 40,000 | 1 | Randomised, 0.5 s, no gap; 10 × ~6 h sessions | Concept-level | Open with free IEEE login | 99 GB | Single subject. Near-chance single-trial classification reported. |
| 17 | **MindBigData**: [mindbigdata.com/opendb](http://mindbigdata.com/opendb/) | 2014–23 | **1** (author) | Consumer: EPOC 14, Insight 5, Muse 4, MindWave 1, plus custom 64/128 | 128–512 Hz | "IMAGENET of the brain": ILSVRC images; MNIST digits; Visual-MNIST | IN: 14,012 | IN: 14,012 trials (×5 ch); MNIST: ~65 k EPOC, ~41 k Muse, … | 1 | IN: 3 s viewing, 3 s black | Concept-level | ODbL 1.0 / DbCL; open | 0.06–3.7 GB | Single subject. Loosely controlled. The "70k / 1.2M signals" figures are per channel. Noise-robustness / consumer pretraining only. |
| 18 | **EIT-1M**: [arXiv 2407.01884](https://arxiv.org/abs/2407.01884), eit-1m.github.io | 2024 | 5 | 64 actiCHamp Plus | 1000 Hz (1024 per CrossPT table) | CIFAR-10 32×32 images alternating with text | 60 k | ~600 k visual events claimed | — | 50 ms events, ~1 s interval | Low (10 classes) | MIT (HF); **only 1 session public** | 1.9 GB public | Tiny images. Mostly unreleased. |

**Long tail of small open object-EEG sets (all CC0 on OpenNeuro unless stated).** Useful for subject and hardware diversity, weak for stimulus diversity.

| Dataset | Subj | Hardware / fs | Stimuli & design | Notes |
|---|---|---|---|---|
| ds004018 (Grootswagers 2019) | 16 | 64 ch BrainVision | 200 objects, RSVP 5/20 Hz | 11 GB |
| ds004252 (Moerel 2026) | 16 | — | Objects × 8 rotations, 5/20 Hz | 20 GB |
| ds005087 (Robinson 2025) | 20 | — | Objects/words, hemifield, 5 Hz | 13 GB |
| ds004816 / ds004817 | 15 / 20 | — | Objects + letters RSVP attention | |
| ds003885 / ds003887 | 23 / 23 | — | Animacy / movement objects | |
| ds007162 (2026) | 34 | — | 242 "challenge vs control" images, 200 ms + 100 ms, sequences of 14 | 65 GB |
| ds007964 (2026) | 19 | 128 ch | Objects, 3.33 Hz (100 ms on, 200 ms ISI) | 20 GB |
| ds005648 (Kidder/Grootswagers 2026) | 21 | — | Object-space dimensions | 17 GB |
| ds009134 (2026) | 28 | — | Kanizsa / partial objects RSVP | 25 GB |
| **ds007012 FOODEEG** (2026) | 117 | BioSemi BDF | Food images, 2 s × 3 categorisations; image count unv | 32 GB |
| ds005697 PerceiveImagine | 51 | 64 ch SynAmps2, 1000 Hz | 340 images, 6 s view + 6 s imagery | 72 GB |
| ds005363 ORHA | 43 | 64 ch, 1000 Hz | 64 images (faces/animals/places/objects) | 19 GB |
| ds005106 | 42 **infants** | — | 200 images / 50 objects RSVP | 1.3 GB, Sci Data 2025 |
| ds002814 | 21 | EEG + fMRI | Category localiser | |
| ds004306 | 12 | 124 ch ANT | 3 concepts, perception + imagery | |
| nm000242 (Gao 2026) | 22 | 32 ch Neuracle, 1000 Hz | 10-class **visual imagery** cue task, 16,800 trials | CC-BY-NC-ND |

Rough total for the long tail: **~500 subjects, ~0.3–0.6 M trials** (unv, from typical RSVP session lengths). Most of these labs (Grootswagers/Carlson/Robinson) use BrainVision 64-ch at 1000 Hz with THINGS-like object photos.

**Other video / naturalistic EEG (brief)**

| Dataset | Subj | Hardware / fs | Stimuli | Licence / size | Notes |
|---|---|---|---|---|---|
| NATVIEW NKI EEG-fMRI ([nm000254](https://nemar.org/dataset/nm000254); Telesford 2023) | 22 | 61 EEG + EOG + ECG, BrainCap MR, 5 kHz | Despicable Me (EN/HU), The Present, Inscapes, 3 monkey movies | Open (INDI terms; licence unv); 256 GB | In-scanner gradient/BCG artefacts |
| HAD-MEEG ([ds007353](https://openneuro.org/datasets/ds007353), released 2026-12-07) | EEG on 28 | — | HACS action clips, 180 classes | CC0; 194 GB with MEG | Clip counts and EEG specs unv |
| KU Leuven Video-EEG ([nm000417](https://nemar.org/dataset/nm000417)) | 19 | BioSemi 64, 2048 Hz | 63 min muted YouTube action videos | CC-BY-4.0; videos via YouTube IDs | |
| CineBrain (CVPR 2026; HF Fudan-fMRI/CineBrain) | 6 | 64 ch EEG + fMRI | ~6 h *Big Bang Theory* per subject | Licence unv | |
| Essex Movie Memory ([ds006142](https://openneuro.org/datasets/ds006142)) | 27 | BioSemi 64 | ~152 × 10 s film clips per subject | CC0; 24 GB | |
| BBBD (Zenodo 19241964) | 178 | — | Educational videos, ~110 h | CC-BY; 27 GB | |
| FACED ([nm000112](https://nemar.org/dataset/nm000112)) | 123 | 32 ch | 28 emotion clips | CC-BY | |
| DENS ([ds003751](https://openneuro.org/datasets/ds003751)) | ~40 | EGI 128 | Emotion videos | | |
| SEED / IV / V / VII, DEAP, MAHNOB, DREAMER | — | — | Few long emotion clips | EULA | Low value for image embeddings |
| EgoBrain-Mini ([nm000629](https://nemar.org/dataset/nm000629)) | 40 | **Emotiv 32 ch**, 256 Hz | Egocentric video of the subject's own actions | CC-BY-NC | Not passive viewing; motor artefacts; but same headset family as Alljoined |

---

## 2. MEG (secondary)

| Dataset | Year | Subj | System / fs | Stimuli | Unique | Trials | Reps | Paradigm | THINGS | Licence / size | Caveats |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **THINGS-MEG** ([ds004212](https://openneuro.org/datasets/ds004212); Hebart 2023 eLife) | 2023 | 4 | CTF 275 (272 usable), 1200 Hz, eye tracking | THINGS 1,854 × 12 + 200 test + 100 catch | 22,448 | 108 k (27,048/subj, 12 sessions) | test 12 | 500 ms on, SOA 1.5 ± 0.2 s; oddball | Yes; same images as THINGS-EEG1 main set (unv) | CC0; 255 GB | 4 subjects |
| **NOD-MEG** ([ds005810](https://openneuro.org/datasets/ds005810)) | 2025 | 30 | CTF 275, 1200 Hz | ImageNet-1k | ~57 k | ~57 k (9 subj × 4,000; 21 × 1,000) | 1 | 800 ms on, 700 ± 200 ms; animacy task | Partial | CC0; 192 GB | Same cohort as NOD-EEG/fMRI |
| **Active Visual Semantics (AVS)** ([arXiv 2609.01055](https://arxiv.org/abs/2609.01055); s3://kietzmannlab-avs) | 2026 | 5 | MEGIN TRIUX 306, 1000 Hz + EyeLink | NSD/COCO scenes (incl. shared1000) | 4,080 | 20,400 scenes; >200 k fixation epochs | 1 | **Free viewing** 4 s; captions on 25% of trials | No (COCO-Stuff labels) | CC-BY-4.0; 663 GiB | Saccade artefacts; images not redistributed |
| Cichy 2014 / 2016 | 2014–16 | 16 / 15 | Elekta 306, 1000 Hz | 92 objects / 118 ImageNet | 92 / 118 | — | 30–60 | 500 ms | — | Licence unv | Low stimulus diversity |
| Memtrain ([ds008725](https://openneuro.org/datasets/ds008725)) | 2026 | 31 | TRIUX 306 | 96 objects | 96 | 30 reps/session | 30 | — | — | CC0; 355 GB | Low stimulus diversity |
| HAD-MEEG ([ds007353](https://openneuro.org/datasets/ds007353)) | 2026 | 30 MEG | — | HACS action videos | — | — | — | — | — | CC0 | — |
| Cogitate M-EEG (Sci Data 2026) | 2026 | 100 | MEG 306 + **simultaneous 64-ch EEG** | Faces, objects, letters, false fonts | Small set | — | — | Durations 0.5 / 1 / 1.5 s | — | Access terms unv | Many subjects, few stimuli |
| Reality-TV OPM-MEG ([ds005346](https://openneuro.org/datasets/ds005346)) | 2025 | 30 | 64-ch OPM | TV episode | — | — | — | — | — | CC0 | Only open OPM naturalistic set found |
| ForrestGump-MEG ([ds003633](https://openneuro.org/datasets/ds003633)) | — | 11 | CTF 275 | Full film | — | — | — | — | — | CC0 | Film not distributed |
| Cam-CAN | — | ~650 | Elekta 306 | Passive audiovisual task (the movie is fMRI only) | — | — | — | — | — | DUA | — |

MEG total for diverse-image sets (THINGS-MEG + NOD-MEG + AVS): about **39 subjects and ~185 k image trials**, plus ~200 k fixation epochs.

## 3. fMRI appendix (one line each)

- **NSD:** 8 subj, 7T, ~73 k COCO (9–10 k per subject × 3); free DUA.
- **NSD-synthetic** (2026, 284 images; unv).
- **THINGS-fMRI** (ds004192): 3 subj, 8,740 images / 720 concepts + 100 test × 12; CC0.
- **LAION-fMRI** (Hebart lab, AWS): 5 subj, 7T, 165 h, >25 k LAION images; fMRI CC0, images by DUA.
- **CNeuroMod-THINGS:** 4 subj (unv counts).
- **BOLD5000** (ds001499): 4 subj, ~5.2 k images.
- **NOD-fMRI** (ds004496): 30 subj, ImageNet, same people as NOD-M/EEG.
- **Deep Image Reconstruction** (ds001506): 3 subj, 1,200 train × 5 + 50 test × 24.
- **BOLD Moments** (ds005165): 10 subj, 1,102 videos, same as EMD.
- **HAD-fMRI** (ds004488): 30 subj, HACS actions.
- **HCP 7T movie:** 184 subj; DUA.
- **CNeuroMod / Algonauts 2025:** Friends + movies, 4–6 subj, ~65 h/subj.
- **Open-fMIND** (arXiv 2611.21215): 11,379 subj, an fMRI foundation-model corpus.

## 4. Large unlabeled / non-visual EEG for self-supervised pretraining (brief)

- **TUH EEG Corpus (TUEG):** ~27 k h, ~15 k patients, ~70 k recordings, clinical 19–31 ch; free signed DUA. Sub-corpora TUAB/TUSZ/TUEV/TUAR/TUSL/TUEP.
- **EEGDash Corpus v0** (arXiv 2611.06356, Nov 2026): 77 public datasets, **14,074 h, 7,272 subjects**, harmonised with REVE's recipe into one Zarr store; gated HF, licence per dataset. A retrained REVE-Base on it ≈ the released weights. **The most practical openly redistributable SSL corpus.**
- **EEGDash catalogue / NEMAR:** ~1,000 BIDS datasets, 49 k+ subjects (site claim); NEMAR hosts ~400 `nm*` plus ~600 OpenNeuro mirrors.
- **REVE** (arXiv 2510.21585, NeurIPS 2025): pretrained on 61,415 h / 92 datasets / 24,274 subjects (clinical 50.6 k h, mostly TUEG). Weights reve-base/large; 200 Hz input. Already a frozen-probe baseline in Track 1, reaching 84.8% top-5 on THINGS-EEG2.
- **HBN-EEG:** 3,122 subjects, 128 ch, all tasks (~several thousand h; movies ~470 h). CC-BY-SA.
- **LaBraM** corpus (~2,500 h); **CBraMod** (TUEG only).
- **CAUEEG** (~1.2 k subj, DUA), **TDBrain** (1,274 subj, DUA), **MPI-LEMON** (227 subj, open), **NMT** (~2.4 k recordings), **Siena** (14 subj).
- **MOABB/BNCI** collections: dozens of BCI sets, ~457 h in REVE's BCI bucket.
- **2026 consumer data:** Muse sleep-onset (NeurIPS 2026 Track 3; 203 subj, 157 h, 4 ch, 128 Hz); EgoBrain-Mini (Emotiv 32 ch, 63 h); MindBigData (EPOC/Insight/Muse). These are the only sizeable public consumer-headset corpora besides Alljoined-1.6M.

---

## 5. Which combinations give the most variability

1. **Core image-paired pool (do this first): Alljoined-1.6M + THINGS-EEG2 + THINGS-EEG1.**
   - **Cross-headset pairs on identical images.** Alljoined-1.6M and THINGS-EEG2 use the exact same 16,740 images and the same 5 Hz protocol, on Emotiv 32 ch / 256 Hz vs actiCHamp 64 ch / 1 kHz. Nowhere else can you learn a headset-invariant mapping with the stimulus held fixed.
   - **Subject breadth.** THINGS-EEG1 adds 50 subjects at 10 Hz RSVP over all 1,854 concepts.
   - **Size.** Together ≈3.8 M trials, 80 subjects, 3 rigs and 2 presentation rates.
   - All three are the competition's public sets.
2. **Add MSS (ds005589) and NOD-EEG (ds005811) for stimulus and hardware breadth.**
   - Both are Neuroscan 122/64 ch; MSS is at 1 kHz, NOD-EEG at 500 Hz.
   - They add ~66 k new images (10 k VOC/ImageNet + 56 k ImageNet single-trial), 51 subjects, ~0.9 M trials and a slow-presentation regime.
   - MSS needs sequence-level splits (class-blocked RSVP).
3. **Add EEG-ImageNet (Stage 2 only, or all with cross-session splits), Alljoined-1 (BioSemi, COCO/NSD) and Kaneshiro (EGI)** for amplifier and cap diversity: BioSemi, EGI geodesic, Neuroscan.
4. **Video: AVMoments-EEG + EMD + SEED-DV.**
   - Together ~182 k clip trials, 36 subjects, ~3.5 k unique clips; ANT / actiCHamp-128 / Neuroscan.
   - EMD has THINGS-concept labels per video, so it bridges to image embeddings. Take frame-level DINOv2 or V-JEPA targets.
5. **Subject-count and SSL breadth: HBN movies (~2.6 k children) + the long-tail CC0 object-RSVP sets (~500 adults) + EEGDash Corpus v0 / TUEG.** These give montage and subject variability for a channel-agnostic encoder, not semantic supervision.
6. **Consumer / 32-ch Emotiv specific: Alljoined-1.6M is the only large image set.** EgoBrain-Mini (Emotiv 32, 63 h) and MindBigData (EPOC/Insight) give same-vendor unlabeled or noisy-labelled data, useful for SSL toward the sealed montage.
7. **MEG for multimodal / teacher pretraining:**
   - THINGS-MEG shares images with THINGS-EEG1, NOD-MEG shares images with NOD-EEG, and AVS shares images with Alljoined-1 / NSD.
   - These shared-stimulus links enable cross-modal alignment (e.g. an MEG teacher distilled into EEG).

**Leakage and confound warnings**
- **THINGS-EEG1 covers all 1,854 concepts, including THINGS-EEG2's 200 test concepts.** THINGS-MEG and THINGS-fMRI do too. If you pretrain on these and evaluate "zero-shot" on THINGS-EEG2 test, concepts leak; exact-image overlap is possible but its extent is unv. Exclude THINGS-EEG2 test concepts from pretraining when reporting on that benchmark.
- **Alljoined-1.6M test images = THINGS-EEG2 test images.** Never train on either test split if evaluating on the other.
- **Block-design data** (EEG-CVPR40, EEG-ImageNet Stage 1, SEED-DV concept blocks, MSS class-blocked RSVP): labels are confounded with slow drifts. Use only with block-, run- or session-held-out splits, or for SSL without labels.
- **Licences:**
  - Alljoined-1 and -1.6M, Gao 2026: CC-BY-NC-ND plus extra terms. Non-commercial; derivatives restricted.
  - SEED-DV: signed EULA.
  - TUEG: DUA.
  - Most OpenNeuro sets: CC0.

## 6. Totals if pooled (approximate)

| Pool | Subjects | Trials / hours | Unique stimuli |
|---|---|---|---|
| Competition public set (THINGS-EEG1 + EEG2 + Alljoined-1 + Alljoined-1.6M) | 88 | **≈3.85 M** | ~23 k THINGS + 960 NSD |
| + MSS, NOD-EEG, EEG-ImageNet, Kaneshiro, EEGFaceSem, EEG-3D, CVPR40, Ahmed, MindBigData-IN | **~215** | **≈5.1 M** | **~130 k** (THINGS ~23 k + NOD 56 k + Ahmed 40 k + MSS 10 k + EEG-ImageNet 4 k + CVPR40 2 k + small sets; some ImageNet overlap) |
| + long-tail CC0 object sets | **~700** adults (+42 infants) | **≈5.4–5.7 M** (long tail unv) | — |
| Video EEG (AVMoments + EMD + SEED-DV) | 36 | ≈182 k clip trials (~3.5 k clips) | — |
| Video EEG + HBN movies + other naturalistic sets | ~3,000 | ~470 h (HBN) + ~150 h (others) continuous viewing | — |
| MEG visual (THINGS-MEG + NOD-MEG + AVS) | ~39 | ≈185 k trials (+200 k fixation epochs) | — |
| SSL corpora | ~7 k (EEGDash v0) to ~25 k (REVE) | 14 k h (EEGDash v0, open) to ~61 k h (REVE, incl. TUEG under DUA) | — |

Of the ~5 M labelled static-image EEG trials, about **33% are consumer Emotiv** (Alljoined-1.6M) and **~42% are BrainVision actiCHamp** (THINGS-EEG1/2). The rest is Neuroscan, BioSemi and EGI. The pool is dominated by **5–10 Hz RSVP** with single or few repeats, so it averages poorly except on the THINGS-EEG2 / Alljoined test sets (80 reps).

---

### Unverified or open items

- THINGS-EEG1 "63/128 ch" (some subjects with 128 ch?).
- Image-level overlap between the THINGS-EEG1 and THINGS-EEG2 training sets.
- Whether the THINGS-MEG test images = THINGS-EEG2 test images.
- MSS repeat schedule.
- SEED-DV hardware and size.
- EEGFaceSem hardware and unique-image count.
- FOODEEG image count.
- EIT-1M full release.
- CineBrain licence.
- HAD-MEEG EEG specs.
- Cogitate access terms.
- Long-tail trial counts.
- Whether the Emotiv 32 channel names (PO9/PO10/O9/O10) exist in the THINGS-EEG1/2 actiCHamp montages; check channels.tsv before name-matching.

> Update 2026-12-09: the HF repo Alljoined/Alljoined-1.6M is no longer gated (API `gated: false`; card
> licence CC-BY-NC-SA-4.0). Its `preprocessed_eeg/sub-XX/preprocessed_eeg_{training,test}_flat.npy` are
> pickled numpy objects (~5.3 GB per subject, 107 GB in total); stimuli are named `repr_eeg2/images/NNNNN.jpg`
> with THINGS-EEG2 `category_name` + `category_img_num`. Fetched by `scripts/fetch_alljoined.sh` via
> hf-mirror.com (direct connections to huggingface.co time out here).

**Cleanup 2026-12-09.** Deleted the Alljoined-1.6M release files (`alljoined/raw`, 100 GB) after all 20 users were
converted and verified (`alljoined/compact`, 25 GB, is the working copy; `prepare_alljoined.sh` now exits once
conversion is complete instead of refetching). Re-fetch with `scripts/fetch_alljoined.sh` if a re-conversion is ever
needed. Also deleted the R0 sub-01 data variants (`realism/{causal,causal_whitened,offline,release}`, 10 GB;
results kept in `docs/experiments/realism_gap_sub01.md`, regenerable with `scripts/run_r0_sub01.sh`).
