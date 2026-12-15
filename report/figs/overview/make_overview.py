"""One-page visual overview: what changed from M0 to M4, what the hypernetwork is, how it acts at calibration,
and how it is meta-trained. Writes overview.html; render.py turns it into figures/overview.{png,pdf}.

Every number is taken from report/main.tex and the code facts checked for figures/arch_*.tex.
Colours follow figures/pipeline.tex: blue = developer-trained, orange = per user, aqua = per query, grey = frozen."""
import html, pathlib, re

HERE = pathlib.Path(__file__).parent
BLUE, ORANGE, AQUA, GREY, RED, INK, MUTED = "#257de0", "#f47230", "#00a383", "#8a8f98", "#d63c4a", "#1d2330", "#6b7280"
FILL = {"blue": ("#e9f2fd", BLUE), "orange": ("#fff0e8", ORANGE), "aqua": ("#e3f6f1", AQUA),
        "grey": ("#f0f1f3", GREY), "red": ("#fdecee", RED), "white": ("#ffffff", "#c9cdd4")}


def fmt(s):
    """Tiny markup for SVG text: x_h, x_{1..5}, x^{-v}, *italic*, **bold**."""
    s = html.escape(s, quote=False)
    s = re.sub(r"\*\*(.+?)\*\*", r'<tspan font-weight="600">\1</tspan>', s)
    s = re.sub(r"\*(.+?)\*", r'<tspan font-style="italic">\1</tspan>', s)
    s = re.sub(r"_\{(.+?)\}", r'<tspan baseline-shift="sub" font-size="72%">\1</tspan>', s)
    s = re.sub(r"\^\{(.+?)\}", r'<tspan baseline-shift="super" font-size="72%">\1</tspan>', s)
    s = re.sub(r"_([A-Za-z0-9ψθ])", r'<tspan baseline-shift="sub" font-size="72%">\1</tspan>', s)
    return s


class SVG:
    def __init__(self, w, h):
        self.w, self.h, self.items = w, h, []

    def text(self, x, y, lines, size=17, color=INK, anchor="middle", weight=400, lh=1.28):
        if isinstance(lines, str):
            lines = [lines]
        n = len(lines)
        y0 = y - (n - 1) * size * lh / 2
        for i, ln in enumerate(lines):
            sz, col, wt = size, color, weight
            if ln.startswith("~"):          # small muted line
                ln, sz, col = ln[1:], size * 0.82, MUTED
            if ln.startswith("!"):          # bold line
                ln, wt = ln[1:], 600
            self.items.append(f'<text x="{x}" y="{y0 + i * size * lh:.1f}" font-size="{sz:.1f}" fill="{col}" '
                              f'font-weight="{wt}" text-anchor="{anchor}" dominant-baseline="central">{fmt(ln)}</text>')

    def box(self, x, y, w, h, lines, kind="white", size=17, dashed=False, r=10, title=None, stack=False):
        fill, stroke = FILL[kind]
        dash = ' stroke-dasharray="7 5"' if dashed else ""
        if stack:
            for d in (10, 5):
                self.items.append(f'<rect x="{x + d}" y="{y - d}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="1.6"/>')
        self.items.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="2"{dash}/>')
        if title:
            self.text(x + w / 2, y + 20, "!" + title, size=size, color=stroke if kind not in ("white", "grey") else INK)
            self.text(x + w / 2, y + 20 + (h - 20) / 2, lines, size=size * 0.9)
        else:
            self.text(x + w / 2, y + h / 2, lines, size=size)
        return (x, y, w, h)

    def arrow(self, pts, color=INK, dashed=False, width=2, label=None, lpos=None, lsize=15, lanchor="middle", head=True):
        d = "M " + " L ".join(f"{px} {py}" for px, py in pts)
        dash = ' stroke-dasharray="8 6"' if dashed else ""
        mid = {INK: "a-ink", BLUE: "a-blue", ORANGE: "a-orange", AQUA: "a-aqua", RED: "a-red", GREY: "a-grey"}[color]
        m = f' marker-end="url(#{mid})"' if head else ""
        self.items.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}"{dash}{m}/>')
        if label:
            lx, ly = lpos
            self.text(lx, ly, label, size=lsize, color=color, anchor=lanchor)

    def render(self, view=None):
        y0, h = view if view else (0, self.h)
        markers = "".join(
            f'<marker id="{n}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
            f'<path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>'
            for n, c in (("a-ink", INK), ("a-blue", BLUE), ("a-orange", ORANGE), ("a-aqua", AQUA), ("a-red", RED), ("a-grey", GREY)))
        return (f'<svg viewBox="0 {y0} {self.w} {h}" width="{self.w}" height="{h}" xmlns="http://www.w3.org/2000/svg">'
                f"<defs>{markers}</defs>" + "\n".join(self.items) + "</svg>")


# ---------------------------------------------------------------- panel 1: what changed, M0 -> M4
MODELS = [
    ("M0", "ATM-S baseline", "3.4", "3.7", [
        ("trunk", "channel tokens → 1 transformer block → temporal-spatial conv → 1440-d", False),
        ("head → target", "1 head (1024-d) → final CLIP ViT-H/14 embedding", False),
        ("training", "averages of 1–4 viewings; + masked-reconstruction loss", False),
        ("new user", "no calibration: nothing; 300 labels: input adapter x + Wx + b", False)]),
    ("M1", "+ input hypernetwork", "6.5", "7.8", [
        ("trunk", "4 transformer blocks", True),
        ("head → target", "+ 2nd head → ResNet-50 stage-3 (mid-level) features", True),
        ("training", "batches grouped by user", True),
        ("new user", "hypernetwork: EEG covariance → rank-8 input adapter W₀, trained with the encoder; hubness correction", True)]),
    ("M2", "SESAME-style encoder", "7.3", "8.1", [
        ("trunk", "back to 1 block", True),
        ("head → target", "5 heads (128-d) → centred intermediate layers of 4 vision models", True),
        ("training", "4-viewing averages; SubjectMix + synthetic users; no reconstruction", True),
        ("new user", "recentre on the user's mean embedding u_h; input adapter x + Ax", True)]),
    ("M3", "train on 1–4 viewings", "8.1", "9.0", [
        ("trunk", "=", False), ("head → target", "=", False),
        ("training", "random 1–4-viewing averages", True),
        ("new user", "=", False)]),
    ("M4", "+ amortised per-user correction", "8.0", "9.5", [
        ("trunk", "= (encoder frozen at test)", False), ("head → target", "=", False), ("training", "=", False),
        ("new user", "+ closed-form ridge map per head; its 11 settings come from the hypernetwork g_ψ (panels 2–4)", True)]),
]


def md(s):
    s = html.escape(s, quote=False)
    s = re.sub(r"_([A-Za-zψ0-9])", r"<sub>\1</sub>", s)
    return s


def panel1():
    cards = []
    for i, (name, sub, z, c, rows) in enumerate(MODELS):
        body = "".join(
            f'<div class="row{" new" if new else ""}"><div class="rk">{k}</div><div class="rv">{md(v)}</div></div>'
            for k, v, new in rows)
        cls = "card last" if name == "M4" else "card"
        cards.append(f'<div class="{cls}"><div class="ch"><span class="mn">{name}</span> <span class="ms">{md(sub)}</span></div>{body}'
                     f'<div class="score"><span>test Top-1, new user</span><b>{z}%</b><i>no calib.</i><b>{c}%</b><i>300 labels</i></div></div>')
        if i < len(MODELS) - 1:
            cards.append('<div class="arr">→</div>')
    return (f'<section class="p1"><h2><span class="num">1</span> What changed in the architecture, M0 → M4 '
            f'<small>(highlighted: changed relative to the model on the left; “=” unchanged)</small></h2>'
            f'<div class="cards">{"".join(cards)}</div></section>')


# ---------------------------------------------------------------- panel 2: what the hypernetwork is
def panel2(view=None):
    s = SVG(760, 800)
    s.text(380, 26, "g_ψ reads 28 numbers about the new user and returns 11 settings", size=18, color=MUTED)
    # inputs
    groups = [("how much data · 3", ["log *n* (unlabeled)", "log(*m*+1) (labeled)", "log *k* (viewings)"], 70),
              ("how far the user is · 10", ["‖u_h‖: offset of the mean", "‖ē_h‖: norm of the mean", "~5 heads × 2"], 230),
              ("how well the labels fit · 15", ["leave-one-out Top-1", "of the ridge map at", "λ ∈ {1, 30, 1000}", "~5 heads × 3"], 395)]
    ins = []
    for t, ln, y in groups:
        h = 50 + 24 * len(ln)
        s.box(14, y, 230, h, ln, "orange", size=16, title=t)
        ins.append((244, y + h / 2))
    # network
    cols = [(330, 9, "64"), (440, 9, "64")]
    nodes = []
    for cx, n, lab in cols:
        ys = [130 + i * 40 for i in range(n)]
        nodes.append([(cx, y) for y in ys])
    outx = 545
    out_groups = [("a", 1, 120), ("λ", 5, 250), ("w", 5, 470)]
    outs = []
    for name, n, y0 in out_groups:
        for j in range(n):
            outs.append((outx, y0 + j * 30, name))
    for (x0, y0) in ins:
        for (x1, y1) in nodes[0]:
            s.items.append(f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y1}" stroke="#c4ccd8" stroke-width="0.8"/>')
    for (x0, y0) in nodes[0]:
        for (x1, y1) in nodes[1]:
            s.items.append(f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y1}" stroke="#c4ccd8" stroke-width="0.8"/>')
    for (x0, y0) in nodes[1]:
        for (x1, y1, _) in outs:
            s.items.append(f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y1}" stroke="#c4ccd8" stroke-width="0.6"/>')
    for col, (cx, n, lab) in zip(nodes, cols):
        for (x, y) in col:
            s.items.append(f'<circle cx="{x}" cy="{y}" r="11" fill="#e9f2fd" stroke="{BLUE}" stroke-width="2"/>')
        s.text(cx, 130 + 9 * 40 + 4, ["⋮", lab, "~GELU"], size=17, color=BLUE)
    colour = {"a": ORANGE, "λ": ORANGE, "w": AQUA}
    for (x, y, nm) in outs:
        s.items.append(f'<circle cx="{x}" cy="{y}" r="10" fill="white" stroke="{colour[nm]}" stroke-width="2.2"/>')
    s.text(385, 640, "!MLP 28 → 64 → 64 → 11  ·  6,731 parameters", size=17, color=BLUE)
    # output descriptions
    s.box(568, 92, 186, 72, ["!a ∈ (0.5, 1.5)", "how much of the user's", "offset to subtract"], "white", size=15)
    s.box(568, 222, 186, 176, ["!λ_{1..5} ∈ (1.5, 600)", "ridge strength per head:", "small λ = trust the", "user's labels, large λ =", "stay near the", "shared decoder"], "white", size=15)
    s.box(568, 452, 186, 112, ["!w_{1..5} > 0, sum 5", "how much each head", "counts in the score"], "white", size=15)
    # contrast with M1
    s.box(14, 680, 740, 106, ["!Not the M1 hypernetwork.  M1 mapped a user's EEG covariance (2,079 numbers) to a rank-8",
                              "63 × 63 input transform (1.9 M parameters) and was trained together with the encoder.",
                              "g_ψ never touches the EEG or the encoder: it only sets 11 knobs of a closed-form correction."],
          "grey", size=15.5)
    return s.render(view)


# ---------------------------------------------------------------- panel 3: how it acts at calibration
def panel3(view=None):
    s = SVG(760, 800)
    s.text(380, 26, "one new user: seconds of compute, no gradient steps on the encoder", size=18, color=MUTED)
    s.box(14, 56, 220, 92, ["!unlabeled trials", "n = 50 (17 s) … 4000", "images unknown"], "orange", size=16)
    s.box(14, 166, 220, 92, ["!labeled trials", "m = 0 … 1000", "300 = 1.7 min"], "orange", size=16)
    s.box(14, 300, 220, 80, ["!query", "one single trial"], "aqua", size=16)
    s.box(290, 56, 150, 324, ["!encoder", "f_θ", "frozen", "", "5 heads", "128-d each", "e_h"], "grey", size=16)
    for y in (102, 212, 340):
        s.arrow([(234, y), (288, y)])
    # step boxes
    s.box(492, 56, 254, 92, ["!1  offset", "u_h = mean e_h − mean", "training target"], "orange", size=15.5)
    s.box(492, 166, 254, 92, ["!2  ridge fit (closed form)", "R_h = (ZᵀZ + λ_h I)^{−1}Zᵀ(Q − σ_hZ)", "~Z: user's embeddings, Q: targets"], "orange", size=15.5)
    s.box(492, 290, 254, 112, ["!3  correct the query", "z = nrm(e_h − a·u_h)", "y_h = σ_h z + z R_h"], "aqua", size=15.5)
    s.box(492, 420, 254, 82, ["!4  score 200 images", "Σ_h w_h cos(y_h, t_h) + adapter"], "aqua", size=15.5)
    s.arrow([(440, 102), (490, 102)])
    s.arrow([(440, 212), (490, 212)])
    s.arrow([(440, 340), (490, 340)])
    s.arrow([(619, 148), (619, 164)], ORANGE)
    s.arrow([(619, 258), (619, 288)], ORANGE)
    s.arrow([(619, 402), (619, 418)], AQUA)
    # hypernetwork
    s.box(160, 418, 210, 84, ["!hypernetwork g_ψ", "→ 11 settings"], "blue", size=16)
    s.arrow([(330, 380), (330, 416)], GREY, label="28 summaries of the", lpos=(322, 392), lanchor="end", lsize=14)
    s.text(322, 408, "user's embeddings", size=14, color=GREY, anchor="end")
    s.arrow([(370, 440), (462, 440), (462, 232), (490, 232)], BLUE, label="λ_h", lpos=(450, 225), lanchor="end")
    s.arrow([(370, 460), (472, 460), (472, 372), (490, 372)], BLUE, label="a", lpos=(480, 384), lanchor="start")
    s.arrow([(370, 482), (490, 482)], BLUE, label="w_h", lpos=(430, 497))
    # mini chart: M3 vs M4 against m
    ms, m4, m3 = ["0", "30", "100", "300", "1000"], [9.42, 10.22, 11.04, 11.73, 12.24], [9.44, 9.47, 10.10, 10.69, 11.21]
    X0, Y0, W, H = 90, 560, 470, 180
    s.text(X0 - 8, Y0 - 16, "Top-1 (%), new users, single trials (validation)", size=15, color=MUTED, anchor="start")
    def px(i): return X0 + 30 + i * (W - 60) / 4
    def py(v): return Y0 + H - (v - 9) / (12.5 - 9) * H
    for v in (9, 10, 11, 12):
        s.items.append(f'<line x1="{X0}" y1="{py(v)}" x2="{X0 + W}" y2="{py(v)}" stroke="#e5e7eb"/>')
        s.text(X0 - 10, py(v), str(v), size=14, color=MUTED, anchor="end")
    for i, m in enumerate(ms):
        s.text(px(i), Y0 + H + 18, m, size=14, color=MUTED)
    s.text(X0 + W / 2, Y0 + H + 42, "labeled calibration trials m", size=15, color=MUTED)
    for ys, col, lab in ((m3, BLUE, "input adapter only (M3)"), (m4, ORANGE, "+ ridge correction set by g_ψ (M4)")):
        pts = " ".join(f"{px(i)},{py(v)}" for i, v in enumerate(ys))
        s.items.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="3"/>')
        for i, v in enumerate(ys):
            s.items.append(f'<circle cx="{px(i)}" cy="{py(v)}" r="5.5" fill="{col}" stroke="white" stroke-width="1.5"/>')
        s.text(px(4) + 14, py(ys[-1]), lab.split(" (")[0], size=14, color=col, anchor="start")
    s.text(px(4) + 14, py(m4[-1]) + 18, "(M4)", size=14, color=ORANGE, anchor="start")
    s.text(px(4) + 14, py(m3[-1]) + 18, "(M3)", size=14, color=BLUE, anchor="start")
    s.text(px(3), py(m4[3]) - 26, "+1.0 at m = 300", size=15, color=ORANGE, weight=600)
    return s.render(view)


# ---------------------------------------------------------------- panel 4: how it is learnt
def panel4(view=None):
    s = SVG(760, 800)
    s.text(380, 26, "meta-trained once per held-out user u on the other 9, then frozen", size=18, color=MUTED)
    s.box(14, 66, 220, 118, ["!training user v", "one of the 9 users", "≠ u"], "white", size=16)
    s.box(290, 66, 214, 118, ["!backbone f_θ^{(−v)}", "the fold that held", "v out · frozen"], "grey", size=16, stack=True)
    s.box(560, 66, 186, 118, ["!embeddings", "out of sample:", "v looks like a", "new user"], "grey", size=15.5)
    s.arrow([(234, 125), (288, 125)])
    s.arrow([(504, 125), (558, 125)])
    s.box(14, 236, 732, 92, ["!episode = a simulated new user:  pick v,  n ~ log-uniform 50 … 4000 unlabeled,",
                             "m ∈ {0, 30, 100, 300, 1000} labeled,  trials of 1, 2 or 4 viewings,  200 held-out query trials"],
          "orange", size=15.5)
    s.arrow([(653, 184), (653, 234)])
    s.box(14, 380, 160, 84, ["!28 summaries", "no gradient"], "grey", size=15.5)
    s.box(214, 380, 150, 84, ["!g_ψ", "a, λ_h, w_h"], "blue", size=16)
    s.box(404, 380, 160, 84, ["!ridge map", "closed form"], "orange", size=15.5)
    s.box(604, 380, 142, 84, ["!200-way", "cross-entropy", "on queries"], "aqua", size=15)
    s.arrow([(94, 328), (94, 378)])
    s.arrow([(500, 328), (500, 378)])
    s.arrow([(174, 422), (212, 422)])
    s.arrow([(364, 422), (402, 422)])
    s.arrow([(564, 422), (602, 422)])
    s.arrow([(675, 464), (675, 506), (289, 506), (289, 466)], BLUE, dashed=True)
    s.text(482, 524, "gradient reaches only ψ (through a, λ via the linear solve, and w)", size=15, color=BLUE)
    s.text(482, 546, "Adam, lr 10^{−3}, 3000 steps × 8 episodes; encoder, heads and targets frozen", size=15, color=BLUE)
    s.box(14, 592, 732, 194, ["!Why cross-fit?  A backbone has already fitted its own training users,",
                              "so their in-sample embeddings show none of the shift a new user brings, and a",
                              "correction learnt on them has nothing to learn. Each training user is therefore",
                              "embedded by the backbone that never saw them. The earlier alternative, an input",
                              "hypernetwork trained jointly with the encoder on its own users, cost",
                              "2.2 / 2.8 points (no calibration / 300 labels)."],
          "red", size=15.5, dashed=True)
    return s.render(view)


CSS = """
@import url('fonts.css');
* { box-sizing: border-box; margin: 0 }
body { width: 2400px; background: #fff; font-family: Inter, 'Noto Sans Math', sans-serif; color: #1d2330; padding: 36px 44px 30px }
h1 { font-family: 'Space Grotesk', Inter, sans-serif; font-size: 40px; font-weight: 700; letter-spacing: -.5px }
.lead { font-size: 21px; color: #4b5563; margin: 6px 0 18px }
.legend { display: flex; gap: 26px; font-size: 18px; color: #4b5563; margin-bottom: 18px }
.legend span::before { content: ""; display: inline-block; width: 18px; height: 18px; border-radius: 4px; vertical-align: -3px; margin-right: 8px; border: 2px solid var(--c); background: var(--f) }
h2 { font-family: 'Space Grotesk', Inter, sans-serif; font-size: 26px; font-weight: 700; margin-bottom: 12px }
h2 small { font-family: Inter; font-weight: 400; font-size: 17px; color: #6b7280 }
.num { display: inline-block; width: 34px; height: 34px; border-radius: 50%; background: #1d2330; color: #fff; text-align: center; line-height: 34px; font-size: 20px; margin-right: 8px }
.cards { display: flex; align-items: stretch; gap: 0 }
.card { flex: 1; border: 2px solid #c9cdd4; border-radius: 12px; padding: 12px 14px 10px; display: flex; flex-direction: column; background: #fff }
.card.last { border-color: #f47230; box-shadow: 0 0 0 3px #fff0e8 }
.arr { align-self: center; font-size: 30px; color: #9aa1ab; padding: 0 8px }
.ch { margin-bottom: 6px } .mn { font-family: 'Space Grotesk'; font-weight: 700; font-size: 26px } .ms { font-size: 18px; font-weight: 600; color: #4b5563 }
.row { display: grid; grid-template-columns: 92px 1fr; gap: 8px; padding: 5px 6px; border-radius: 6px; font-size: 16.5px; line-height: 1.3; margin-bottom: 3px }
.row .rk { color: #6b7280; font-size: 14.5px; padding-top: 1px }
.row.new { background: #e9f2fd; box-shadow: inset 3px 0 0 #257de0 }
.card.last .row.new { background: #fff0e8; box-shadow: inset 3px 0 0 #f47230 }
.score { margin-top: auto; padding-top: 8px; border-top: 1px solid #e5e7eb; display: grid; grid-template-columns: auto auto auto auto auto; align-items: baseline; gap: 6px; font-size: 15px; color: #6b7280 }
.score b { font-size: 24px; color: #1d2330; font-weight: 600 } .score i { font-style: normal; font-size: 14px; margin-right: 6px }
.score span { grid-column: 1 / -1 }
.bottom { display: flex; gap: 22px; margin-top: 26px }
.bottom > section { flex: 1; border-top: 3px solid #1d2330; padding-top: 12px }
.foot { margin-top: 14px; font-size: 15px; color: #6b7280 }
"""


def main():
    legend = "".join(f'<span style="--c:{c};--f:{f}">{t}</span>' for t, (f, c) in (
        ("trained once by the developer", FILL["blue"]), ("frozen", FILL["grey"]),
        ("computed per new user", FILL["orange"]), ("computed per query trial", FILL["aqua"])))
    page = f"""<!doctype html><html><head><meta charset="utf-8"><style>{CSS}</style></head><body>
<h1>How the decoder changed, and how it adapts to a new user</h1>
<p class="lead">EEG → image retrieval, 200 candidate images, a new user never seen in training (leave-one-user-out over 10 users). Top-1 chance is 0.5%.</p>
<div class="legend">{legend}</div>
{panel1()}
<div class="bottom">
<section><h2><span class="num">2</span> What the hypernetwork is</h2>{panel2()}</section>
<section><h2><span class="num">3</span> How it acts at calibration</h2>{panel3()}</section>
<section><h2><span class="num">4</span> How it is learnt</h2>{panel4()}</section>
</div>
<p class="foot">Top-1 in panel 1: test set, single trials, mean of 10 held-out users (the report's main results table). Panel 3 chart: validation images, 1000 unlabeled trials. nrm: scale to unit length; t<sub>h</sub>: the image's target from frozen vision layer h; σ<sub>h</sub>: least-squares scale of Q on Z. Full block diagrams with tensor shapes and parameter counts are in the report’s method section.</p>
</body></html>"""
    (HERE / "overview.html").write_text(page)


CROPS = {  # slide crops of panels 2-4: (panel, y0, height) in SVG units
    "ov_hyper": (panel2, 50, 605), "ov_calib_flow": (panel3, 44, 466), "ov_calib_chart": (panel3, 528, 266),
    "ov_meta_flow": (panel4, 50, 512), "ov_meta_why": (panel4, 586, 206)}


def crops():
    divs = "".join(f'<div id="{k}" style="display:inline-block;background:#fff;padding:6px">{f(view=(y, h))}</div><br>'
                   for k, (f, y, h) in CROPS.items())
    (HERE / "crops.html").write_text(f'<!doctype html><html><head><meta charset="utf-8"><style>{CSS}</style></head>'
                                     f'<body style="width:auto">{divs}</body></html>')


if __name__ == "__main__":
    main()
    crops()
