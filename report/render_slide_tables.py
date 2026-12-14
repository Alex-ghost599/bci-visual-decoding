#!/usr/bin/env python3
"""Render each page of slide_tables.pdf to a transparent PNG in figures/table_<name>.png (needs pymupdf).

Images are drawn at 2x for a display scale of 2.7 px per pt (10 pt text = 27 px on a 1920 x 1080 slide);
the display size in px is printed for each image.
Usage (from report/): pdflatex slide_tables.tex && python render_slide_tables.py
"""

from pathlib import Path

import pymupdf

HERE = Path(__file__).resolve().parent
NAMES = ["within", "newuser", "reps", "works", "ask", "controls", "dir1", "negative", "method"]
K = 2.7

doc = pymupdf.open(HERE / "slide_tables.pdf")
assert len(doc) == len(NAMES), f"{len(doc)} pages, expected {len(NAMES)}"
for name, page in zip(NAMES, doc):
    out = HERE / "figures" / f"table_{name}.png"
    page.get_pixmap(matrix=pymupdf.Matrix(2 * K, 2 * K), alpha=True).save(out)
    print(f"{out.name}: display {round(page.rect.width * K)} x {round(page.rect.height * K)} px")
