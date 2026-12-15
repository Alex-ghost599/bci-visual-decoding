# Report and defence slides

| File | What it is |
|---|---|
| `main.tex`, `main.pdf` | Course report (Direction 2: new user, single trial; reproduction of ATM-S) |
| `slides.tex`, `slides.pdf` | Defence talk: 10 slides, one message per slide, both approaches (known person: standard benchmark; new person: single trial), no backup slides; the previous 23-slide deck is in git history (commit 1984bce) |
| `slides_notes.tex`, `slides_notes.pdf` | The same slides with speaker notes and timings (7 min) |
| `make_figures.py` | Figure 1 of the report, from the result JSONs under `/workspace/data/bci/autoresearch` |
| `make_talk_figures.py` | Talk charts `figures/talk_*.pdf`: known-person staircase and vision-target comparison, per-person new-person result, training-people forecast (measured vs extrapolated); talk_reps.pdf is no longer used |
| `figures/stim/`, `figures/icons/` | Talk pictures: THINGS-EEG2 test images (THINGS database); OpenMoji icons (CC BY-SA 4.0, credited on the last slide) |
| `make_slide_figures.py` | Slide charts (`figures/slide_*.pdf`), from numbers copied from the report (each with its source) and, for the signal and repetitions charts, from `/workspace/data/bci/data_nature/{ceiling,kcurve_stats}.json`; needs matplotlib and scipy |
| `figs/fig_*.py`, `figs/style.py` | Report figures on the data (recording, signal, averaging, budget, sessions) → `figures/fig_*.pdf` |
| `figures/arch_encoder.tex`, `arch_adapt.tex`, `arch_meta.tex` | TikZ architecture figures of the report (Figures 3-5): encoder and what M0-M4 change, per-user adaptation, cross-fitted meta-training; `figs/arch_*_test.tex` compile each alone |
| `figs/overview/make_overview.py`, `render.py` | One-page visual overview (architecture changes, hypernetwork, calibration, meta-training) → `figures/overview.{png,pdf}`, plus the slide crops `figures/ov_*.png`; HTML/SVG rendered with Playwright and headless Chromium (`CHROME=<path> python render.py`) |
| `check_style.py` | Style lint for `main.tex` |
| `slide_tables.tex`, `slide_tables.pdf` | The slides' tables and method formulas, one per page, for the HTML version of the deck |
| `render_slide_tables.py` | Renders those pages to `figures/table_*.png` (needs pymupdf) |

## Build

From this directory: `latexmk -pdf main.tex`, `latexmk -pdf slides.tex`, `latexmk -pdf slides_notes.tex`.
On Overleaf: upload this directory and set the main file to `main.tex` or `slides.tex`.
pdfLaTeX only; packages are standard (beamer, tikz, booktabs, tgheros).

## Before the defence

- Fill in the two names once, at the top of `slides.tex` (`\nameA`, `\nameB`).
- The report's Contributions section is still a placeholder.
- Known-person numbers (slides 4, 5) come from `docs/RESULTS.md` on `main`; all others from `main.tex`.
- Rebuild charts and tables after any change to the report's numbers: `python make_slide_figures.py`, then
  `pdflatex slide_tables.tex && python render_slide_tables.py` for the HTML deck, and
  `python figs/overview/make_overview.py && python figs/overview/render.py` for the overview and its slide crops.
- Test numbers (single trial) lead on the slides; validation numbers are in the footers. Say "about two minutes" or
  "300 calibration trials (1.7 min)", never "one minute of calibration".

## Terms used in the slides

- **Trial**: one presentation of one image and the 1 s of EEG after it.
- **Repetitions**: trials of the same image averaged before decoding; single trial = 1 repetition.
- **Calibration trials**: a new user's trials of images the system shows on purpose, so it knows the answer
  (300 trials = 1.7 min in the room, at 0.346 s of room time per presentation).
- **Unlabeled trials**: a new user's EEG without knowing which image was shown (50 trials = 17 s).
