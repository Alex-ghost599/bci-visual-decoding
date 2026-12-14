# Report and defence slides

| File | What it is |
|---|---|
| `main.tex`, `main.pdf` | Course report (Direction 2: new user, single trial; reproduction of ATM-S) |
| `slides.tex`, `slides.pdf` | Defence slides: 12 slides for the 7-minute talk, then 5 backup slides for questions |
| `slides_notes.tex`, `slides_notes.pdf` | The same slides with speaker notes and timings (about 6 min 50 s in total) |
| `make_figures.py` | Figure 1 of the report, from the result JSONs under `/workspace/data/bci/autoresearch` |
| `make_slide_figures.py` | Slide charts (`figures/slide_*.pdf`), from numbers copied from the report; needs only matplotlib |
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
- Direction 1's numbers (known user, slides 4 and 15) come from `docs/RESULTS.md` on `main`; Direction 2's from `main.tex`.

## Terms used in the slides

- **Trial**: one presentation of one image and the 1 s of EEG after it.
- **Repetitions**: trials of the same image averaged before decoding; single trial = 1 repetition.
- **Calibration trials**: a new user's trials of images the system shows on purpose, so it knows the answer
  (300 trials = 1 minute).
- **Unlabeled trials**: a new user's EEG without knowing which image was shown.
