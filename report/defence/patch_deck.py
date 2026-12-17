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
Output: report/defence/EEG_Visual_Decoding_Defence.pdf: 10 slides, a thank-you slide, a clickable Q&A index,
        then Q&A 1-20 (the team's Q&A deck) and Q&A 21-22 (main slides 3 and 10, moved out of the talk).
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
OUT = HERE / "EEG_Visual_Decoding_Defence.pdf"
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

    def drop(self, old: str):
        """Remove a whole span of text."""
        for s in self.spans():
            if s["text"].strip() == old:
                r = fitz.Rect(s["bbox"])
                self.erase_text(fitz.Rect(r.x0 + 0.5, r.y0 + 1, r.x1 - 0.5, r.y1 - 1))
                return
        raise KeyError(old)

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
                if align == "center" and x is None:
                    x = (r.x0 + r.x1) / 2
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
        "Training and a hub correction raised Top-1 to 60.70%"),
    5: ("All ten participants improved over the corrected baseline",
        "All ten participants improved over the baseline"),
    4: ("Which image features best matched the EEG?",
        "A middle layer of CLIP was the best target for the EEG"),
    7: ("With 300 labels, Top-1 rose from 3.66% to 9.51%",
        "With 300 labeled trials, Top-1 rose from 3.66% to 9.51%"),
    8: ("More viewings improved accuracy but took longer",
        "Averaging trials raised accuracy but slowed decisions"),
    9: ("Single-trial accuracy was 1.49% on a consumer headset",
        "On a consumer headset, accuracy fell far below the lab"),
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
                               "trials of each image instead of using one.", 16.4, BODY)
    pg.replace("The timing curve uses within-user template matching. The electrode experiment measures "
               "new-user validation accuracy.",
               "The timing curve uses within-user template matching. Both Top-1 values are ATM-S test results "
               "for known users.")


# ---------------------------------------------------------------- slide 7: training, calibration, hypernetwork
def slide7(page: fitz.Page):
    pg = Page(page)
    pg.replace("Adapting a shared encoder to a new user", "We train the decoder once and adapt it to each person")
    pg.erase_text(fitz.Rect(40, 68, 920, 419), graphics=True)
    pg.replace("We held out 200 concepts for validation. The test user can still influence the correction network "
               "through other folds (Q&A slide 11).",
               "The test person can still influence the hypernetwork through other folds (Q&A 11).")
    rows = [("Once, on nine people", PLUM, "train a shared encoder and the hypernetwork"),
            ("For each new person", MAGENTA, "recenter  →  fit a small input adapter  →  add a ridge correction")]
    y = 82
    for lab, col, txt in rows:
        page.draw_rect(fitz.Rect(56, y, 904, y + 34), color=None, fill=rgb(ROWPINK), radius=0.2)
        pg.text(70.0, y + 22.5, lab, 15.5, col, bold=True)
        pg.text(262.0, y + 22.5, txt, 15.0, BODY)
        y += 42

    pg.text(56.0, 200.0, "The hypernetwork reads the person’s calibration data and sets 11 correction settings",
            16.5, "#101010", bold=True)
    ins = [("How much data", "trial counts, labeled and unlabeled"),
           ("How far the person is", "size of the offset and of the mean embedding"),
           ("How well labels fit", "leave-one-out accuracy at three penalty levels")]
    outs = [("How much offset to remove", "1 setting"),
            ("How much to trust the labels", "1 penalty per visual target (5)"),
            ("How much each target counts", "1 weight per visual target (5)")]
    bw, bh, gap, y0 = 282, 44, 9, 220
    mid = fitz.Rect(372, 238, 588, 352)
    for k, (t, d) in enumerate(ins):
        r = fitz.Rect(56, y0 + k * (bh + gap), 56 + bw, y0 + k * (bh + gap) + bh)
        page.draw_rect(r, color=rgb("#e7c9da"), fill=rgb(ROWPINK), width=0.8, radius=0.12)
        pg.text(r.x0 + 11, r.y0 + 18, t, 14.0, PLUM, bold=True)
        pg.text(r.x0 + 11, r.y0 + 35, d, 12.5, BODY)
        arrow(page, (r.x1 + 2, (r.y0 + r.y1) / 2), (mid.x0 - 2, mid.y0 + 22 + k * 35), "#9a8f95", 1.1, 6)
    page.draw_rect(mid, color=rgb(PLUM), fill=rgb(PLUM), width=0.8, radius=0.1)
    cx = (mid.x0 + mid.x1) / 2
    pg.text(cx, mid.y0 + 42, "Hypernetwork", 18.0, "#ffffff", bold=True, align="center")
    pg.text(cx, mid.y0 + 64, "28 numbers in, 11 settings out", 12.8, "#ffffff", align="center")
    pg.text(cx, mid.y0 + 82, "6,731 weights", 12.8, "#fdd6e8", align="center")
    for k, (t, d) in enumerate(outs):
        r = fitz.Rect(904 - bw, y0 + k * (bh + gap), 904, y0 + k * (bh + gap) + bh)
        page.draw_rect(r, color=rgb("#e7c9da"), fill=rgb(ROWPINK), width=0.8, radius=0.12)
        pg.text(r.x0 + 11, r.y0 + 18, t, 14.0, MAGENTA, bold=True)
        pg.text(r.x0 + 11, r.y0 + 35, d, 12.5, BODY)
        arrow(page, (mid.x1 + 2, mid.y0 + 22 + k * 35), (r.x0 - 2, (r.y0 + r.y1) / 2), "#9a8f95", 1.1, 6)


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
    pg.replace("M4   Per-user correction", "Ridge correction (final)")
    pg.replace("M4 beat M0 on Top-1 for all ten users. Mean Top-5 rose from 13.22% to 27.90%.",
               "The final model beat ATM-S for all ten users. Mean Top-5 rose from 13.22% to 27.90%.")


# ---------------------------------------------------------------- slide 11: scaling
U = np.array([2, 4, 6, 9])
VAL300 = np.array([6.5625, 8.65, 9.9, 10.775])  # validation Top-1, 300 labels, 4 held-out users
HOURS_PER_PERSON = 9.7


def mpl_style():
    font_manager.fontManager.addfont(str(REG))
    font_manager.fontManager.addfont(str(BOLD))
    name = font_manager.FontProperties(fname=str(REG)).get_name()
    plt.rcParams.update({"font.family": name, "font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.spines.left": False, "axes.edgecolor": "#9a8f95",
                         "xtick.color": NOTE, "ytick.color": NOTE, "axes.labelcolor": BODY,
                         "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
                         "xtick.major.size": 0, "ytick.major.size": 0, "pdf.fonttype": 42})


def to_pdf(fig) -> fitz.Document:
    buf = io.BytesIO()
    fig.savefig(buf, format="pdf")
    plt.close(fig)
    return fitz.open("pdf", buf.getvalue())


def forecast_chart(w_pt: float, h_pt: float) -> bytes:
    mpl_style()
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


# ---------------------------------------------------------------- slide 4: known users, step by step
STEPS = [("ATM-S\nbaseline", 25.15), ("Training\nrecipe", 38.60), ("One model\nfor all", 42.50),
         ("Middle CLIP\nlayer", 48.95), ("Hub\ncorrection", 60.70)]   # test Top-1, 80 trials, 10 people


def staircase_chart(w_pt, h_pt):
    mpl_style()
    fig, ax = plt.subplots(figsize=(w_pt / 72, h_pt / 72))
    x = np.arange(len(STEPS))
    vals = [v for _, v in STEPS]
    for i, v in enumerate(vals):
        if i == 0:
            ax.bar(i, v, width=0.62, color="#b8a9b1", zorder=2)
        else:
            gain = v - vals[i - 1]
            ax.bar(i, vals[i - 1], width=0.62, color="#efe3ea", zorder=2)
            c = PLUM if i < 3 else PINK
            ax.bar(i, gain, bottom=vals[i - 1], width=0.62, color=c, zorder=2)
            ax.text(i, v + 6.2, f"+{gain:.2f}", ha="center", fontsize=12, color=c, fontweight="bold")
        ax.text(i, v + 1.6, f"{v:.2f}", ha="center", fontsize=12.5, color=INK, fontweight="bold")
    ax.set_xticks(x, [n for n, _ in STEPS], fontsize=11.5)
    ax.set_ylim(0, 72)
    ax.set_yticks([0, 20, 40, 60])
    ax.set_xlim(-0.55, len(STEPS) - 0.45)
    fig.subplots_adjust(left=0.08, right=0.995, top=0.99, bottom=0.17)
    return to_pdf(fig)


def slide4(page: fitz.Page):
    pg = Page(page)
    pg.erase_text(fitz.Rect(40, 118, 920, 481), graphics=True)
    pg.text(56.0, 150.0, "TEST TOP-1 (%) AFTER EACH CHANGE", 13.2, PLUM, bold=True)
    page.show_pdf_page(fitz.Rect(50, 160, 520, 476), staircase_chart(470, 316), 0)
    blocks = [
        ("Better training recipe", "+13.45", PLUM, "1–4 trial averages, warm-up and a regression loss."),
        ("One model for all ten people", "+3.90", PLUM, "Joint training, then a small adapter per person."),
        ("Target and hub correction", "+18.20", PINK,
         "A middle CLIP layer (+6.45, slide 4) and a correction for images that win too often (+11.75, "
         "slide 5)."),
    ]
    y = 160.0
    for title, gain, col, body in blocks:
        page.draw_line((552, y - 18), (904, y - 18), color=rgb(col), width=1.2)
        pg.text(552.0, y + 2, title, 16.0, col, bold=True)
        pg.text(904.0, y + 2, gain, 16.0, col, bold=True, align="right")
        y = pg.para(552.0, y + 24, 352, body, 13.6, BODY, lead=1.22) + 30
    pg.replace("Test accuracy (%)     •     10 users     •     80 trials per image     •     We correct each query "
               "independently using a training reference set.",
               "Test Top-1 (%)     •     10 users     •     80 trials per image     •     Raw scores for the first "
               "four bars, then with the hub correction")


# ---------------------------------------------------------------- slide 5: which image features
TARGETS = [("DINOv2 class token", 31.15), ("CLIP, sharp and blurred inputs", 39.80),
           ("CLIP, final embedding", 42.50), ("CLIP, block −4", 48.95)]   # raw test Top-1, 80 trials


def targets_chart(w_pt, h_pt):
    mpl_style()
    plt.rcParams.update({"axes.grid": False})
    fig, ax = plt.subplots(figsize=(w_pt / 72, h_pt / 72))
    y = np.arange(len(TARGETS))[::-1]
    for yy, (n, v) in zip(y, TARGETS):
        c = PINK if "block" in n else ("#b8a9b1" if "DINO" in n else PLUM)
        ax.barh(yy, v, height=0.62, color=c)
        ax.text(v + 0.8, yy, f"{v:.2f}", va="center", fontsize=12, color=INK, fontweight="bold")
    ax.set_yticks(y, [n for n, _ in TARGETS], fontsize=11.5)
    ax.set_xlim(0, 58)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    fig.subplots_adjust(left=0.40, right=0.995, top=0.99, bottom=0.01)
    return to_pdf(fig)


def slide5(page: fitz.Page):
    pg = Page(page)
    page.add_redact_annot(fitz.Rect(50, 140, 170, 260), fill=False)      # the deck's own elephant photo
    page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_REMOVE, graphics=fitz.PDF_REDACT_LINE_ART_NONE,
                          text=fitz.PDF_REDACT_TEXT_NONE)
    pg.erase_text(fitz.Rect(40, 118, 920, 481), graphics=True)
    stim = HERE.parent / "figures" / "stim" / "elephant.jpg"
    # CLIP diagram
    pg.text(56.0, 150.0, "WHERE THE TARGET COMES FROM", 13.2, PLUM, bold=True)
    page.insert_image(fitz.Rect(56, 164, 134, 242), filename=str(stim))
    arrow(page, (138, 203), (160, 203), "#9a8f95", 1.2, 6)
    n, x0, w, gap = 9, 166, 18, 5
    xe = x0 + n * (w + gap) - gap
    pg.text((x0 + xe) / 2, 168.0, "CLIP’s image encoder: 32 blocks", 11.5, NOTE, align="center")
    for k in range(n):
        x = x0 + k * (w + gap)
        hi = k == n - 4
        page.draw_rect(fitz.Rect(x, 174, x + w, 234), color=None,
                       fill=rgb(PINK if hi else "#e9d6e1"), radius=0.25)
    arrow(page, (xe + 4, 203), (xe + 26, 203), "#9a8f95", 1.2, 6)
    pg.text(xe + 30, 199.0, "Final embedding", 12.5, PLUM, bold=True)
    pg.text(xe + 30, 215.0, "“an elephant”", 12.0, BODY)
    xh = x0 + (n - 4) * (w + gap) + w / 2
    arrow(page, (xh, 236), (xh, 262), PINK, 1.4, 6)
    pg.text(max(xh, 260.0), 280.0, "Block −4: mid-level features such as shapes, parts and textures", 12.5, PINK,
            bold=True, align="center")
    # target comparison
    pg.text(56.0, 322.0, "TEST TOP-1 (%) BY TARGET", 13.2, PLUM, bold=True)
    page.show_pdf_page(fitz.Rect(56, 332, 520, 470), targets_chart(464, 138), 0)
    # right column
    blocks = [
        ("Why a middle layer?", "+6.45", PINK,
         "Image information in the EEG peaks about 110 ms after onset (Q&A 21), likely while vision is "
         "still mid-level."),
    ]
    y = 160.0
    for title, gain, col, body in blocks:
        page.draw_line((552, y - 18), (904, y - 18), color=rgb(col), width=1.2)
        pg.text(552.0, y + 2, title, 16.0, col, bold=True)
        if gain:
            pg.text(904.0, y + 2, gain, 16.0, col, bold=True, align="right")
        y = pg.para(552.0, y + 24, 352, body, 13.6, BODY, lead=1.22) + 52


# ---------------------------------------------------------------- slide 9: "trials" instead of "viewings"
def slide6(page: fitz.Page):
    Page(page).replace("CORRECTED TEST TOP-1 BY PARTICIPANT", "HUB-CORRECTED TEST TOP-1 BY PARTICIPANT")


def slide9(page: fitz.Page):
    pg = Page(page)
    pg.replace("NEW USERS     /     REPEATED VIEWINGS", "NEW USERS     /     REPEATED TRIALS", align="right")
    pg.replace("Viewings per image and presentation time", "Trials per image and presentation time",
               align="center")
    pg.replace("Viewings", "Trials per image")
    pg.replace("Why gains slow after 3–4 viewings", "Why gains slow after 3–4 trials")
    pg.replace("viewings, the fitted model attributes more of the", "trials, the fitted model attributes more of the")


# ---------------------------------------------------------------- slide 10: headset with 1 and 80 trials
CONDITIONS = [("Known user, lab\n80 trials", 60.70, PLUM), ("New user, lab\n80 trials", 50.67, PLUM),
              ("New user, headset\n80 trials", 10.15, PINK), ("New user, lab\n1 trial", 9.51, PLUM),
              ("New user, headset\n1 trial", 1.49, PINK), ("Chance", 0.50, "#9a8f95")]
# headset: Alljoined-1.6M, 20 users, clip + 56 ms shift, 300 labels (docs/experiments/final_results.md, section 7)


def headset_chart(w_pt, h_pt):
    mpl_style()
    plt.rcParams.update({"axes.grid": False})
    fig, ax = plt.subplots(figsize=(w_pt / 72, h_pt / 72))
    y = np.arange(len(CONDITIONS))[::-1]
    for yy, (n, v, c) in zip(y, CONDITIONS):
        ax.barh(yy, max(v, 0.25), height=0.62, color=c)
        ax.text(v + 0.9, yy, f"{v:.2f}%", va="center", fontsize=12.5, color=INK, fontweight="bold")
    ax.set_yticks(y, [n for n, _, _ in CONDITIONS], fontsize=11.5)
    ax.set_xlim(0, 72)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    fig.subplots_adjust(left=0.30, right=0.995, top=0.99, bottom=0.01)
    return to_pdf(fig)


def slide10(page: fitz.Page):
    pg = Page(page)
    pg.erase_text(fitz.Rect(40, 128, 560, 481), graphics=True)
    pg.text(56.0, 150.0, "TEST TOP-1 BY RECORDING CONDITION", 13.2, PLUM, bold=True)
    page.show_pdf_page(fitz.Rect(56, 162, 546, 474), headset_chart(490, 312), 0)
    pg.erase_text(fitz.Rect(565, 276, 920, 481), graphics=True)
    pg.text(572.0, 306.0, "Lab and headset, 300 labels", 19.2, "#101010", bold=True)
    x0, x1, cols = 572, 904, [(818, "1 trial"), (904, "80 trials")]
    ty = 322
    page.draw_rect(fitz.Rect(x0, ty, x1, ty + 32), color=None, fill=rgb(BAND))
    page.draw_line((x0, ty), (x1, ty), color=rgb(PLUM), width=1.05)
    pg.text(x0 + 8, ty + 21, "Recording", 13.7, "#262626", bold=True)
    for cx, lab in cols:
        pg.text(cx - 8, ty + 21, lab, 13.7, "#262626", bold=True, align="right")
    rows = [("Laboratory EEG", "9.51%", "50.67%", False), ("Consumer headset", "1.49%", "10.15%", True)]
    y = ty + 32
    for name, a, b, hi in rows:
        if hi:
            page.draw_rect(fitz.Rect(x0, y, x1, y + 40), color=None, fill=rgb(ROWPINK))
        col = DARKPLUM if hi else "#262626"
        pg.text(x0 + 8, y + 26, name, 15.8, col, bold=hi)
        pg.text(cols[0][0] - 8, y + 26, a, 15.8, col if hi else BODY, bold=hi, align="right")
        pg.text(cols[1][0] - 8, y + 26, b, 15.8, col if hi else BODY, bold=hi, align="right")
        y += 40
        page.draw_line((x0, y), (x1, y), color=rgb("#dfdbdd" if not hi else "#a67d95"), width=0.8)


# ---------------------------------------------------------------- Q&A deck: "trials" instead of "viewings"
QA_SRC = HERE / "source" / "02_EEG_Visual_Decoding_QA.pdf"


def qa_deck():
    doc = fitz.open(QA_SRC)
    Page(doc[3]).replace("Repeated viewings of the same image", "Repeated trials of the same image")
    Page(doc[8]).replace("labeled trials and viewings.", "labeled trials and trials per query.")
    Page(doc[10]).replace("1, 2 or 4 viewings per example.", "1, 2 or 4 trials per example.")
    Page(doc[17]).replace("noise term a/k falls as the number of viewings k",
                          "noise term a/k falls as the number of trials k")
    Page(doc[19]).replace("One M4 run   /", "Final run   /")
    return doc


# ---------------------------------------------------------------- shorter text on slides 2, 8, 9, 10, 11
def slide2(page: fitz.Page):
    pg = Page(page)
    pg.replace("100 ms per image, then", "100 ms on, 100 ms off")
    pg.drop("100 ms of blank screen.")
    pg.replace("EEG was recorded at 1,000 Hz and", "63 electrodes, first second")
    pg.replace("resampled to 250 Hz.", "Orange: rear electrodes")
    pg.drop("Orange marks the rear electrodes.")
    pg.replace("Each image represents a different", "Top-1: the right image ranks first")
    pg.drop("concept. A Top-1 hit means the")
    pg.drop("correct image ranks first.")
    pg.drop("The recording system filtered EEG at 0.1–100 Hz. We used 0–996 ms after image onset (63 channels × "
            "250 samples).")


def slide8_cut(page: fitz.Page):
    pg = Page(page)
    pg.drop("With the same trained model, score correction raised Top-1 from 8.96% to 9.51% and helped nine users.")
    pg.drop("When we shuffled the candidate labels, validation Top-1 fell to 0.55–0.57%, close to chance (0.50%).")
    pg.replace("Each query uses one trial. Both settings use 4,000 unlabeled trials per user. The second adds 300 "
               "labeled trials.",
               "One trial per query     •     4,000 unlabeled trials per user     •     Shuffled labels: 0.55–0.57% "
               "(chance 0.50%)")


def slide9_cut(page: fitz.Page):
    pg = Page(page)
    pg.erase_text(fitz.Rect(495, 262, 910, 306), graphics=True)      # bits-per-minute row
    page.draw_line((498, 261), (904, 261), color=(0.651, 0.49, 0.584), width=0.8)
    pg.erase_text(fitz.Rect(495, 372, 910, 440))
    pg.para(498.0, 392.0, 400, "After about four trials, most of the remaining error comes from the decoder, not "
                               "from noise.", 16.7, BODY, lead=1.18)
    pg.replace("The table uses 1,000 unlabeled and 300 labeled trials. Bit rates assume five images per second with "
               "no breaks or processing delay.", "The table uses 1,000 unlabeled and 300 labeled trials.")


def slide10_cut(page: fitz.Page):
    pg = Page(page)
    pg.erase_text(fitz.Rect(565, 276, 920, 481), graphics=True)       # table repeated the chart
    pg.para(572.0, 316.0, 332, "With 80 trials, the headset reached 10.15%, about what the lab gets from one "
                               "trial.", 18.0, MAGENTA, bold=True, lead=1.2)


def slide11_cut(page: fitz.Page):
    pg = Page(page)
    pg.erase_text(fitz.Rect(50, 402, 470, 470))
    pg.para(56.1, 422.0, 400, "With 300 labels, 50 or 4,000 unlabeled trials gave the same validation score.",
            16.0, BODY)
    pg.erase_text(fitz.Rect(50, 490, 910, 530))
    pg.text(56.2, 504.5, "Validation Top-1, 300 labels, four held-out users     •     9.7 lab hours per person"
                         "     •     Both curves fit 2–9 people equally well", 12.0, NOTE)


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

    y0, hh = 180, 48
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
        pg.text(r.x0 + 14, r.y0 + 25, title, 15.5, col, bold=True)
        y = r.y0 + 52
        for lead, text in rows:
            pg.text(r.x0 + 14, y, lead, 13.2, "#262626", bold=True)
            pg.text(r.x0 + 14 + 92, y, text, 13.2, BODY)
            y += 22

    vA = fitz.Rect(56, 264, 472, 382)
    vB = fitz.Rect(488, 264, 904, 382)
    variant(vA, "A   Refine the adapter’s weights", [
        ("Predicts", "a structured adapter (electrode × time)"),
        ("Symmetries", "handled by hand"),
        ("Risk", "thousands of values moved by noisy data"),
    ], PLUM)
    variant(vB, "B   Refine a short code", [
        ("Predicts", "16–64 numbers that a generator decodes"),
        ("Symmetries", "absorbed by the generator"),
        ("Risk", "the generator needs many people"),
    ], MAGENTA)
    pg.text(56.0, 430.0, "With few people, A is the safer start. With thousands of users, B should adapt with "
                         "fewer, more stable steps.", 15.0, MAGENTA, bold=True)
    pg.text(56.2, 504.5, "We would develop it first where users are plentiful (recommenders, language models, "
                         "image generation), then test it on EEG.", 12.0, NOTE)


# ---------------------------------------------------------------- one file: 10 slides, thank-you, then all Q&A
MAIN_ORDER = [0, 1, 3, 4, 5, 6, 7, 8, 10, 11]          # slides 3 and 10 move to the Q&A section
MOVED = [(2, 21), (9, 22)]                               # (page in the patched main deck, Q&A number)


def headline(page: fitz.Page) -> str:
    """The slide title: the largest text near the top (titles sit at y < 120 on every layout)."""
    big = [(s["size"], s["text"].strip()) for b in page.get_text("dict")["blocks"] for l in b.get("lines", [])
           for s in l["spans"] if s["text"].strip() and s["bbox"][1] < 120 and s["size"] > 25]
    return max(big)[1]


def number_span(page: fitz.Page):
    for s in Page(page).spans():
        if s["text"].strip().isdigit() and s["size"] > 16 and s["bbox"][0] > 850:
            return s


def set_number(page: fitz.Page, new: str) -> fitz.Rect:
    """Replace the slide number (a 17.3-pt bold span at the right edge); return its area."""
    pg, s = Page(page), number_span(page)
    r = fitz.Rect(s["bbox"])
    pg.erase_text(fitz.Rect(r.x0 - 0.5, r.y0 + 1, r.x1 + 0.5, r.y1 - 1))
    pg.text(r.x1, s["origin"][1], new, s["size"], "#%06x" % s["color"], True, "right")
    return fitz.Rect(r.x1 - 30, r.y0, r.x1, r.y1)


def as_qa(page: fitz.Page, number: int):
    """Give a main-deck slide the Q&A look: crumb shifted left, 'Q&A' tag, Q&A number."""
    pg = Page(page)
    crumb = next(s for s in pg.spans() if s["size"] < 13 and s["bbox"][1] < 60 and "/" in s["text"])
    pg.replace(crumb["text"].strip(), crumb["text"].strip(), align="right", x=792.0)
    pg.text(853.0, crumb["origin"][1], "Q&A", 12.2, PLUM, bold=True, align="right")
    set_number(page, str(number))


def thank_you(page: fitz.Page):
    """Built on the dark conclusion page: background and white logo kept."""
    pg = Page(page)
    pg.erase_text(fitz.Rect(30, 40, 930, 530), graphics=True)
    W = "#ffffff"
    pg.text(48.2, 250.0, "Thank you!", 60.0, W, bold=True)
    pg.text(48.2, 310.0, "Any questions?", 34.0, W)
    pg.text(48.2, 420.0, "Known users: 37.25% → 60.70% with 80 trials.     New users: 3.66% → 9.51% from one trial.",
            16.5, W)
    pg.text(48.2, 471.0, "Alex and Sergei", 16.2, W, bold=True)


def assemble(main: fitz.Document, qa: fitz.Document) -> fitz.Document:
    out = fitz.open()
    for i in MAIN_ORDER:
        out.insert_pdf(main, from_page=i, to_page=i)
    for k in range(1, len(MAIN_ORDER)):
        set_number(out[k], str(k + 1))
    out.insert_pdf(fitz.open(SRC), from_page=11, to_page=11)  # dark conclusion page as the thank-you template
    thank_you(out[len(out) - 1])
    out.insert_pdf(fitz.open(SRC), from_page=10, to_page=10)  # clean white page for the Q&A index
    index_no = len(out) - 1
    first = len(out)
    out.insert_pdf(qa)                                         # Q&A 1-20
    for page_no, number in MOVED:                              # Q&A 21-22
        out.insert_pdf(main, from_page=page_no, to_page=page_no)
        as_qa(out[len(out) - 1], number)
    entries = []
    for n in range(first, len(out)):
        s = number_span(out[n])
        r = fitz.Rect(s["bbox"])
        out[n].insert_link({"kind": fitz.LINK_GOTO, "from": fitz.Rect(r.x1 - 30, r.y0, r.x1, r.y1),
                            "page": index_no})                 # the number jumps back to the index
        entries.append((s["text"].strip(), headline(out[n]), n))

    page = out[index_no]
    pg = Page(page)
    pg.erase_text(fitz.Rect(40, 20, 920, 481), graphics=True)
    pg.erase_text(fitz.Rect(40, 489, 920, 535), graphics=True)
    pg.text(852.0, 48.5, "Q&A", 12.2, PLUM, bold=True, align="right")
    pg.text(56.0, 104.5, "Answers to likely questions", 30.4, INK, bold=True)
    half = (len(entries) + 1) // 2
    for k, (num, title, target) in enumerate(entries):
        col, row = divmod(k, half)
        x, y = 56 + col * 430, 146.0 + row * 30.0
        r = fitz.Rect(x, y - 15, x + 418, y + 8)
        if row % 2 == 0:
            page.draw_rect(r, color=None, fill=rgb(ROWPINK))
        pg.text(x + 8, y, num, 12.5, PLUM, bold=True)
        t = title
        while pg.width(t, 12.0) > 372:
            t = t[:-2].rstrip() + "…"
        pg.text(x + 38, y, t, 12.0, "#262626")
        page.insert_link({"kind": fitz.LINK_GOTO, "from": r, "page": target})
    pg.text(56.2, 504.5, "Click a line to open that slide. Click the number on a Q&A slide to return here.",
            12.0, NOTE)
    return out


def main():
    doc = fitz.open(SRC)
    headlines(doc)
    slide2(doc[1])
    slide3(doc[2])
    slide4(doc[3])
    slide5(doc[4])
    slide7(doc[6])
    Page(doc[5]).move(fitz.Rect(575, 362, 912, 452), -18)
    slide6(doc[5])   # slide 6: even gaps in the right column
    slide8(doc[7])
    slide8_cut(doc[7])
    slide9(doc[8])
    slide9_cut(doc[8])
    slide10(doc[9])
    slide10_cut(doc[9])
    slide11(doc[10])
    slide11_cut(doc[10])
    doc.delete_page(11)                                         # the dark outlook slide
    doc.insert_pdf(fitz.open(SRC), from_page=10, to_page=10)    # clean white page as the template
    slide12(doc[11])
    out = assemble(doc, qa_deck())
    out.set_metadata({**doc.metadata, "title": "EEG visual decoding in known and new users"})
    out.save(OUT, garbage=3, deflate=True)
    print("wrote", OUT, len(out), "pages")


if __name__ == "__main__":
    main()
