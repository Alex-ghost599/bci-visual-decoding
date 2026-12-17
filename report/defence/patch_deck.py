#!/usr/bin/env python3
"""Adjust the team's Impress defence deck (source/01_EEG_Visual_Decoding_Main.pdf) without redrawing it.

Every change uses the deck's own font (HarmonyOS Sans), colours and layout:
  all every headline is a full sentence that states the slide's finding.
  3   one idea: the timing curve, the share of image-specific variance and 1 vs 80 viewings (the electrode
      masking result moved out; it is in Q&A 4).
  7   redrawn: what is trained once, what is done per person, and a diagram of the hypernetwork.
  8   the M0-M4 shorthand is replaced by the model names (legend, axis note, table, headline).
  11  becomes the scaling slide: the calibration table stays; the cohort table is replaced by the forecast chart
      (validation Top-1 with 300 labels on four held-out users against training people, both fitted curves).
  12  becomes the proposed next step: what we did, what we would try next (a hypernetwork that predicts
      structured adapters for each person, refined by a few label-free test-time steps) and the evidence for it.

Usage: python report/defence/patch_deck.py   (needs pymupdf and matplotlib; fonts from FONT_DIR)
Output: report/defence/EEG_Visual_Decoding_Main_v2.pdf
"""

from __future__ import annotations

import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pymupdf as fitz
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
SRC = HERE / "source" / "01_EEG_Visual_Decoding_Main.pdf"
OUT = HERE / "EEG_Visual_Decoding_Main_v2.pdf"
FONT_DIR = Path("/workspace/caches/fonts/harmonyos")
REG, BOLD = FONT_DIR / "HarmonyOS_Sans_Regular.ttf", FONT_DIR / "HarmonyOS_Sans_Bold.ttf"

# the deck's colours (read from the PDF)
PLUM, MAGENTA, PINK = "#881e55", "#a32670", "#d14aa4"
DARKPLUM, ROWPINK, BAND = "#80184e", "#f8e6f1", "#f2f2f2"
INK, BODY, NOTE, GRID = "#000000", "#404040", "#595959", "#dfdbdd"


def rgb(h: str) -> tuple[float, float, float]:
    return tuple(int(h[i:i + 2], 16) / 255 for i in (1, 3, 5))


class Page:
    def __init__(self, page: fitz.Page):
        self.p = page
        self.font = {"hr": fitz.Font(fontfile=str(REG)), "hb": fitz.Font(fontfile=str(BOLD))}

    def spans(self):
        for b in self.p.get_text("dict")["blocks"]:
            for l in b.get("lines", []):
                for s in l["spans"]:
                    yield s

    def erase_text(self, rect: fitz.Rect, graphics: bool = False):
        self.p.add_redact_annot(rect, fill=False)
        self.p.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE,
                                graphics=fitz.PDF_REDACT_LINE_ART_REMOVE_IF_COVERED if graphics
                                else fitz.PDF_REDACT_LINE_ART_NONE,
                                text=fitz.PDF_REDACT_TEXT_REMOVE)

    def width(self, text: str, size: float, bold: bool = False) -> float:
        return self.font["hb" if bold else "hr"].text_length(text, size)

    def text(self, x: float, y: float, text: str, size: float, color: str, bold: bool = False,
             align: str = "left"):
        """y is the baseline."""
        w = self.width(text, size, bold)
        x = x - w if align == "right" else x - w / 2 if align == "center" else x
        self.p.insert_text((x, y), text, fontname="hb" if bold else "hr", fontfile=str(BOLD if bold else REG),
                           fontsize=size, color=rgb(color))

    def para(self, x: float, y: float, width: float, text: str, size: float, color: str, bold: bool = False,
             lead: float = 1.17) -> float:
        """Greedy line wrap; returns the baseline after the last line."""
        line = ""
        for word in text.split():
            trial = (line + " " + word).strip()
            if self.width(trial, size, bold) > width and line:
                self.text(x, y, line, size, color, bold)
                y += size * lead
                line = word
            else:
                line = trial
        if line:
            self.text(x, y, line, size, color, bold)
            y += size * lead
        return y

    def move(self, rect: fitz.Rect, dy: float):
        """Move all text inside rect down by dy (up if negative), keeping font, size and colour."""
        keep = [(s["text"], s["origin"], s["size"], "#%06x" % s["color"], "Bold" in s["font"])
                for s in self.spans() if fitz.Rect(s["bbox"]) in rect and s["text"].strip()]
        self.erase_text(rect)
        for t, (x, y), size, col, bold in keep:
            self.text(x, y + dy, t, size, col, bold)

    def replace(self, old: str, new: str, align: str = "left", x: float | None = None):
        """Replace a whole span in place, keeping its size, colour and weight."""
        for s in self.spans():
            if s["text"].strip() == old:
                bold = "Bold" in s["font"]
                col = "#%06x" % s["color"]
                ox, oy = s["origin"]
                r = fitz.Rect(s["bbox"])
                self.erase_text(fitz.Rect(r.x0 + 0.5, r.y0 + 1, r.x1 - 0.5, r.y1 - 1))
                if align == "right":
                    ox = r.x1
                self.text(x if x is not None else ox, oy, new, s["size"], col, bold, align)
                return
        raise KeyError(old)


def arrow(page: fitz.Page, a, b, color: str, width: float = 1.4, head: float = 7):
    a, b = fitz.Point(a), fitz.Point(b)
    v = b - a
    n = abs(v)
    u = fitz.Point(v.x / n, v.y / n)
    p = fitz.Point(-u.y, u.x)
    base = b - u * head
    page.draw_line(a, base, color=rgb(color), width=width)
    page.draw_polyline([b, base + p * (head * 0.45), base - p * (head * 0.45), b], color=rgb(color),
                       fill=rgb(color), width=0.5, closePath=True)


# ---------------------------------------------------------------- headlines: full sentences
HEADLINES = {  # 0-based page index
    1: ("How do repeated viewings and calibration affect retrieval?",
        "We decode which of 200 images a person was viewing"),
    2: ("Template matching peaks 100–120 ms after image onset",
        "One EEG trial carries little information about the image"),
    3: ("Training and score correction both improved retrieval",
        "Training and score correction raised Top-1 to 60.70%"),
    4: ("Which image features best matched the EEG?",
        "A middle layer of CLIP was the best target for the EEG"),
    7: ("With 300 labels, Top-1 rose from 3.66% to 9.51%",
        "With 300 labeled trials, Top-1 rose from 3.66% to 9.51%"),
    8: ("More viewings improved accuracy but took longer",
        "More viewings raised accuracy but made decisions slower"),
    9: ("Single-trial accuracy was 1.49% on a consumer headset",
        "On a consumer headset, single-trial accuracy fell to 1.49%"),
}


def headlines(doc: fitz.Document):
    for i, (old, new) in HEADLINES.items():
        Page(doc[i]).replace(old, new)


# ---------------------------------------------------------------- slide 3: one idea
def slide3(page: fitz.Page):
    pg = Page(page)
    pg.erase_text(fitz.Rect(520, 228, 910, 420), graphics=True)   # 1-vs-80 table and electrode masking
    pg.move(fitz.Rect(520, 120, 912, 222), 22)
    pg.text(529.0, 318.0, "8.32% → 25.15%", 31.0, PLUM, bold=True)
    pg.para(529.0, 349.0, 372, "ATM-S Top-1 for known users rose about threefold when we averaged 80 "
                               "viewings of each image instead of using one.", 16.4, BODY)
    pg.replace("The timing curve uses within-user template matching. The electrode experiment measures "
               "new-user validation accuracy.",
               "The timing curve uses within-user template matching. Both Top-1 values are ATM-S test results "
               "for known users.")


# ---------------------------------------------------------------- slide 7: training, calibration, hypernetwork
def slide7(page: fitz.Page):
    pg = Page(page)
    pg.replace("Adapting a shared encoder to a new user", "We train the decoder once and adapt it to each person")
    pg.erase_text(fitz.Rect(40, 68, 920, 419), graphics=True)
    PLUMC, MAG = PLUM, MAGENTA

    def steps(x, y, w, color, items):
        for k, t in enumerate(items, 1):
            pg.text(x, y, str(k), 15.5, color, bold=True)
            y = pg.para(x + 22, y, w - 22, t, 15.0, BODY) + 6
        return y

    pg.text(56.0, 98.0, "Once, on nine people", 20.0, PLUMC, bold=True)
    steps(56.0, 124.0, 400, PLUMC, [
        "Train a shared encoder to predict features from middle layers of four vision models.",
        "Train a hypernetwork on simulated new people. Each is embedded by an encoder that never saw them.",
    ])
    pg.text(500.0, 98.0, "For each new person", 20.0, MAG, bold=True)
    steps(500.0, 124.0, 404, MAG, [
        "Subtract the person’s average offset, estimated from unlabeled trials.",
        "Fit a small input adapter on 300 labeled trials.",
        "Add a ridge correction whose settings come from the hypernetwork.",
    ])
    page.draw_line((480, 86), (480, 222), color=rgb("#d3cdd0"), width=0.8)

    # hypernetwork diagram
    page.draw_line((56, 230), (904, 230), color=rgb("#e2dde0"), width=0.6)
    pg.text(56.0, 250.0, "The hypernetwork reads the person’s calibration data and sets 11 correction settings",
            16.5, "#101010", bold=True)
    ins = [("How much data", "trial counts, labeled and unlabeled"),
           ("How far the person is", "size of the offset and of the mean embedding"),
           ("How well labels fit", "leave-one-out accuracy at three penalty levels")]
    outs = [("How much offset to remove", "1 setting"),
            ("How much to trust the labels", "1 penalty per visual target (5)"),
            ("How much each target counts", "1 weight per visual target (5)")]
    bw, bh, gap, y0 = 268, 36, 5, 260
    mid = fitz.Rect(372, 282, 588, 356)
    for k, (t, d) in enumerate(ins):
        r = fitz.Rect(56, y0 + k * (bh + gap), 56 + bw, y0 + k * (bh + gap) + bh)
        page.draw_rect(r, color=rgb("#e7c9da"), fill=rgb(ROWPINK), width=0.8, radius=0.12)
        pg.text(r.x0 + 10, r.y0 + 15, t, 13.2, PLUMC, bold=True)
        pg.text(r.x0 + 10, r.y0 + 30, d, 12.2, BODY)
        arrow(page, (r.x1 + 2, (r.y0 + r.y1) / 2), (mid.x0 - 2, mid.y0 + 13 + k * 24), "#9a8f95", 1.1, 6)
    page.draw_rect(mid, color=rgb(PLUMC), fill=rgb(PLUMC), width=0.8, radius=0.1)
    pg.text((mid.x0 + mid.x1) / 2, mid.y0 + 25, "Hypernetwork", 17.0, "#ffffff", bold=True, align="center")
    pg.text((mid.x0 + mid.x1) / 2, mid.y0 + 45, "28 numbers in, 11 settings out", 12.5, "#ffffff",
            align="center")
    pg.text((mid.x0 + mid.x1) / 2, mid.y0 + 62, "6,731 weights", 12.5, "#fdd6e8", align="center")
    for k, (t, d) in enumerate(outs):
        r = fitz.Rect(904 - bw, y0 + k * (bh + gap), 904, y0 + k * (bh + gap) + bh)
        page.draw_rect(r, color=rgb("#e7c9da"), fill=rgb(ROWPINK), width=0.8, radius=0.12)
        pg.text(r.x0 + 10, r.y0 + 15, t, 13.2, MAG, bold=True)
        pg.text(r.x0 + 10, r.y0 + 30, d, 12.2, BODY)
        arrow(page, (mid.x1 + 2, mid.y0 + 14 + k * 24), (r.x0 - 2, (r.y0 + r.y1) / 2), "#9a8f95", 1.1, 6)
    pg.para(56.0, 401.0, 848, "It is trained across people, so a new person needs no manual tuning. Data counts "
                             "alone explain 76% of its gain over one shared setting.", 13.5, BODY)


# ---------------------------------------------------------------- slide 8: no M0-M4 shorthand
def slide8(page: fitz.Page):
    pg = Page(page)
    pg.replace("M0 baseline", "ATM-S")
    pg.erase_text(fitz.Rect(328, 140, 341, 153), graphics=True)          # old legend dot (before new text)
    pg.replace("M4 final model", "Final model", x=313.0)
    page.draw_circle((304.0, 146.5), 3.86, color=None, fill=rgb(PINK))
    pg.replace("Participants ranked by M4 accuracy with 300 labels",
               "Participants ranked by final-model accuracy", align="center", x=262)
    pg.replace("M0   ATM-S baseline", "ATM-S baseline")
    pg.replace("M1   Mid-level features", "Mid-level image features")
    pg.replace("M2   Five visual targets", "Five visual targets")
    pg.replace("M3   Trained on 1–4 trials", "Training on 1–4 trials")
    pg.replace("M4   Per-user correction", "Per-user correction (final)")
    pg.replace("M4 beat M0 on Top-1 for all ten users. Mean Top-5 rose from 13.22% to 27.90%.",
               "The final model beat ATM-S for all ten users. Mean Top-5 rose from 13.22% to 27.90%.")


# ---------------------------------------------------------------- slide 11: scaling
U = np.array([2, 4, 6, 9])
VAL300 = np.array([6.5625, 8.65, 9.9, 10.775])  # validation Top-1, 300 labels, 4 held-out users
HOURS_PER_PERSON = 9.7


def forecast_chart(w_pt: float, h_pt: float) -> bytes:
    font_manager.fontManager.addfont(str(REG))
    font_manager.fontManager.addfont(str(BOLD))
    name = font_manager.FontProperties(fname=str(REG)).get_name()
    plt.rcParams.update({"font.family": name, "font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.spines.left": False, "axes.edgecolor": "#9a8f95",
                         "xtick.color": NOTE, "ytick.color": NOTE, "axes.labelcolor": BODY,
                         "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
                         "xtick.major.size": 0, "ytick.major.size": 0, "pdf.fonttype": 42})
    b, a = np.polyfit(np.log2(U), VAL300, 1)
    nb, A = np.polyfit(1.0 / U, VAL300, 1)
    f_log = lambda u: a + b * np.log2(u)
    f_sat = lambda u: A + nb / u
    fig, ax = plt.subplots(figsize=(w_pt / 72, h_pt / 72))
    ax.axvspan(12, 60, color=ROWPINK, lw=0, zorder=0)
    ax.text(np.sqrt(12 * 60), 4.6, "Projected", ha="center", fontsize=11, color=NOTE, fontweight="bold")
    uu = np.geomspace(9, 36, 50)
    um = np.geomspace(2, 9, 30)
    ax.plot(um, f_log(um), color=PINK, lw=1.6, ls=(0, (5, 3)), zorder=2)
    ax.plot(um, f_sat(um), color=PLUM, lw=1.6, ls=(0, (1, 2)), zorder=2)
    ax.plot(uu, f_log(uu), color=PINK, lw=2.2, ls=(0, (5, 3)), zorder=2)
    ax.plot(uu, f_sat(uu), color=PLUM, lw=2.2, ls=(0, (1, 2)), zorder=2)
    ax.plot(U, VAL300, "o", color=PINK, ms=7.5, mec="white", mew=1.3, zorder=3)
    for f, c, lab in ((f_log, PINK, "if the trend continues"), (f_sat, PLUM, "if it levels off")):
        ax.plot([36], [f(36)], "o", color="white", mec=c, mew=2, ms=7.5, zorder=3)
        ax.annotate(f"{f(36):.1f}", (36, f(36)), xytext=(7, 0), textcoords="offset points", va="center",
                    fontsize=12, color=c, fontweight="bold")
        ax.annotate(lab, (36, f(36)), xytext=(-8, 11 if c == PINK else -13), textcoords="offset points",
                    va="center", ha="right", fontsize=12, color=c, fontweight="bold")
    ax.annotate("10.8 today", (9, VAL300[-1]), xytext=(-6, 10), textcoords="offset points", ha="right",
                fontsize=12, color=BODY, fontweight="bold")
    ax.set_xscale("log", base=2)
    ticks = [2, 4, 9, 18, 36]
    ax.set_xticks(ticks, [f"{t}\n{round(t * HOURS_PER_PERSON / 5) * 5 if t > 9 else round(t * HOURS_PER_PERSON)} h"
                          for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(1.75, 52)
    ax.set_ylim(4, 17.2)
    ax.set_yticks([4, 8, 12, 16])
    ax.set_xlabel("Training people and lab time to record them", fontsize=11.5, labelpad=6)
    fig.subplots_adjust(left=0.075, right=0.995, top=0.98, bottom=0.25)
    buf = io.BytesIO()
    fig.savefig(buf, format="pdf")
    plt.close(fig)
    return buf.getvalue()


def slide11(page: fitz.Page):
    pg = Page(page)
    # header, title, right column and footer text go; the left calibration table stays
    pg.erase_text(fitz.Rect(480, 30, 870, 60))
    pg.erase_text(fitz.Rect(50, 72, 905, 118))
    pg.erase_text(fitz.Rect(485, 128, 910, 475), graphics=True)
    pg.erase_text(fitz.Rect(50, 490, 910, 530))
    pg.text(852.0, 48.5, "SCALING     /     RECORDING TIME", 12.2, NOTE, bold=True, align="right")
    pg.text(56.0, 104.5, "A new user needs minutes, and more people may help", 30.4, INK, bold=True)
    pg.text(500.2, 155.5, "Training people for the shared model", 20.3, MAGENTA, bold=True)
    chart = fitz.open("pdf", forecast_chart(404, 225))
    page.show_pdf_page(fitz.Rect(500, 172, 904, 397), chart, 0)
    y = pg.para(500.2, 422.0, 404, "From 2 to 9 people, each doubling added about 2 points. Whether "
                                    "that continues beyond nine is untested.", 16.0, BODY)
    pg.text(56.2, 504.5, "Validation Top-1 with 300 labels on four held-out users. Lab time is 9.7 hours per "
                         "person and excludes cap setup. Both curves fit 2–9 people equally well.", 12.0, NOTE)


# ---------------------------------------------------------------- slide 12: proposed next step
def slide12(page: fitz.Page):
    """Built on a clean copy of a white content page (logo and footer rule kept)."""
    pg = Page(page)
    pg.erase_text(fitz.Rect(40, 20, 920, 481), graphics=True)
    pg.erase_text(fitz.Rect(40, 489, 920, 535), graphics=True)
    pg.text(852.0, 48.5, "NEXT STEP     /     PROPOSAL", 12.2, NOTE, bold=True, align="right")
    pg.text(904.4, 49.0, "12", 17.3, PLUM, bold=True, align="right")
    pg.text(56.0, 104.5, "Next, we would predict and refine each person’s adapter", 30.4, INK, bold=True)
    pg.text(56.0, 134.0, "So far, a per-person correction raised new users’ single-trial Top-1 from 3.66% to "
                         "9.51% with 300 labels.", 15.0, BODY)

    # one paradigm: shared pipeline
    LINE, BOXC, grey = "#e7c9da", ROWPINK, "#9a8f95"

    def box(r, title, sub, fill=BOXC, tcol=PLUM, scol=BODY, edge=LINE):
        page.draw_rect(r, color=rgb(edge), fill=rgb(fill), width=0.8, radius=0.12)
        pg.text(r.x0 + 10, r.y0 + 18, title, 13.5, tcol, bold=True)
        pg.text(r.x0 + 10, r.y0 + 35, sub, 12.0, scol)

    y0, hh = 150, 46
    b1 = fitz.Rect(56, y0, 236, y0 + hh)
    b2 = fitz.Rect(262, y0, 432, y0 + hh)
    b3 = fitz.Rect(458, y0, 678, y0 + hh)
    b4 = fitz.Rect(704, y0, 904, y0 + hh)
    box(b1, "Person’s EEG, images", "unlabeled, under a minute")
    box(b2, "Hypernetwork", "trained across people", fill=PLUM, tcol="#ffffff", scol="#fdd6e8", edge=PLUM)
    box(b3, "Person’s adapter", "as weights (A) or a code (B)")
    box(b4, "A few test-time steps", "on the calibration trials")
    for a, b in ((b1, b2), (b2, b3), (b3, b4)):
        arrow(page, (a.x1 + 2, (a.y0 + a.y1) / 2), (b.x0 - 3, (b.y0 + b.y1) / 2), grey, 1.2, 6)

    # two variants of the same paradigm
    def variant(r, title, rows, col):
        page.draw_rect(r, color=rgb(LINE), fill=None, width=0.9, radius=0.05)
        pg.text(r.x0 + 12, r.y0 + 21, title, 14.5, col, bold=True)
        y = r.y0 + 42
        for lead, text in rows:
            pg.text(r.x0 + 12, y, lead, 12.4, "#262626", bold=True)
            pg.text(r.x0 + 12 + 86, y, text, 12.4, BODY)
            y += 17.5

    vA = fitz.Rect(56, 212, 472, 322)
    vB = fitz.Rect(488, 212, 904, 322)
    variant(vA, "A   Refine the adapter’s weights", [
        ("Predicts", "a structured adapter (electrode × time factors)"),
        ("Symmetries", "handled by hand: canonical form, invariant optimizer"),
        ("Strength", "can reach any adapter of that form"),
        ("Risk", "thousands of values moved by noisy data"),
    ], PLUM)
    variant(vB, "B   Refine a short code", [
        ("Predicts", "a code of 16–64 numbers that a generator decodes"),
        ("Symmetries", "absorbed by the generator, learned across people"),
        ("Strength", "steps stay among adapters seen across people"),
        ("Risk", "the generator needs many people to learn from"),
    ], MAGENTA)
    pg.text(56.0, 343.0, "With few people, A is the safer start. With thousands of users, B should adapt with "
                         "fewer, more stable steps.", 14.5, MAGENTA, bold=True)

    # evidence from our results
    page.draw_line((56, 356), (904, 356), color=rgb("#e2dde0"), width=0.6)
    pg.text(56.0, 380.0, "Evidence from our results", 12.5, NOTE, bold=True)
    items = [
        ("93.5%", "of the variation in the average EEG embedding is between people, 0.05% between days."),
        ("11 vs 3,969", "Predicting 11 settings worked with nine people. A full 63×63 adapter lost 2.2–2.8 "
                        "points."),
        ("+0.41, +11.75", "Label-free corrections at test time already helped new and known users."),
        ("+2 per doubling", "Top-1 rose about 2 points per doubling of training people, from 2 to 9."),
    ]
    colw = 200
    for k, (big, text) in enumerate(items):
        x = 56.0 + k * (colw + 16)
        pg.text(x, 404.0, big, 16.0, PLUM, bold=True)
        pg.para(x, 422.0, colw, text, 11.8, BODY, lead=1.22)
    pg.para(56.2, 503.0, 848, "We would first develop it where personalization data are plentiful, such as image "
                              "generation, language models or recommender systems. Then we would test it on EEG, "
                              "starting with a fully supervised structured adapter on our ten people.", 12.0, NOTE)


def main():
    doc = fitz.open(SRC)
    headlines(doc)
    slide3(doc[2])
    slide7(doc[6])
    Page(doc[5]).move(fitz.Rect(575, 362, 912, 452), -18)   # slide 6: even gaps in the right column
    slide8(doc[7])
    slide11(doc[10])
    doc.delete_page(11)                                         # the dark outlook slide
    doc.insert_pdf(fitz.open(SRC), from_page=10, to_page=10)    # clean white page as the template
    slide12(doc[11])
    doc.set_metadata({**doc.metadata, "title": "EEG visual decoding in known and new users — Presentation (v2)"})
    doc.save(OUT, garbage=3, deflate=True)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
