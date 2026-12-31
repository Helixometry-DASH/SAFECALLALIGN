# -*- coding: utf-8 -*-
"""Draws the complete staged STEP-IN architecture as one detailed SVG (drawing reference for the paper figure).
Writes webapp/stepin_figure.svg; webapp/stepin_figure.html embeds it. Pure Python, no dependencies."""
import math, random, os
from xml.sax.saxutils import escape

W, H = 2000, 1210
INK, HOT, BLUE, VIO, AMB, GREY = "#06222e", "#e0146a", "#1f78a8", "#5b5fc7", "#b7791f", "#8a9aa3"
S = []
rnd = random.Random(7)


def rect(x, y, w, h, fill="#ffffff", stroke=INK, sw=1.4, dash=False, rx=8, op=1):
    S.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}" fill-opacity="{op}" '
             f'stroke="{stroke}" stroke-width="{sw}"{" stroke-dasharray=\"6 4\"" if dash else ""}/>')


def text(x, y, s, size=12.5, weight=400, anchor="middle", color=INK, italic=False):
    S.append(f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}" fill="{color}"'
             f'{" font-style=\"italic\"" if italic else ""}>{escape(s)}</text>')


def lines(x, y, ls, size=12.5, lh=17, anchor="middle", color=INK, first_bold=True):
    for i, s in enumerate(ls):
        text(x, y + i * lh, s, size=(size + 1 if i == 0 and first_bold else size), weight=(700 if i == 0 and first_bold else 400),
             anchor=anchor, color=color)


def path(d, color=INK, sw=1.5, dash=False, arrow=True, op=1, fill="none"):
    m = "mh" if color == HOT else ("mb" if color == BLUE else "m")
    S.append(f'<path d="{d}" fill="{fill}" stroke="{color}" stroke-width="{sw}" stroke-opacity="{op}"'
             f'{" stroke-dasharray=\"5 4\"" if dash else ""}{f" marker-end=\"url(#{m})\"" if arrow else ""}/>')


def panel(x, y, w, h, fill, title, num=None, ts=17):
    rect(x, y, w, h, fill=fill, stroke=INK, sw=1, rx=16, op=1)
    if num:
        S.append(f'<circle cx="{x + 24}" cy="{y + 24}" r="14" fill="{INK}"/>')
        text(x + 24, y + 29, num, size=14, weight=700, color="#ffffff")
    text(x + (44 if num else 14), y + 30, title, size=ts, weight=700, anchor="start")


def wave(x, y, w, h, seed=0, color=INK, sw=1.6):
    r = random.Random(seed); n = int(w / 4); d = ""
    for k in range(n):
        env = math.sin(math.pi * (k + 0.5) / n) ** 0.6
        a = (0.25 + 0.75 * r.random()) * env * h / 2
        xx = x + k * 4 + 2
        d += f"M{xx:.1f} {y + h / 2 - a:.1f}L{xx:.1f} {y + h / 2 + a:.1f}"
    S.append(f'<path d="{d}" stroke="{color}" stroke-width="{sw}" stroke-linecap="round"/>')


def cmap(v):  # white -> blue
    v = max(0, min(1, v)); c0, c1 = (240, 247, 251), (16, 86, 140)
    return "#%02x%02x%02x" % tuple(int(c0[i] + (c1[i] - c0[i]) * v) for i in range(3))


def spec(x, y, w, h, cols=16, rows=10, seed=0):
    r = random.Random(seed); cw, ch = w / cols, h / rows
    for i in range(cols):
        for j in range(rows):
            v = (0.9 - j / rows * 0.7) * (0.4 + 0.6 * r.random()) * math.sin(math.pi * (i + .5) / cols) ** .5
            S.append(f'<rect x="{x + i * cw:.1f}" y="{y + j * ch:.1f}" width="{cw + .3:.1f}" height="{ch + .3:.1f}" fill="{cmap(v)}"/>')
    rect(x, y, w, h, fill="none", sw=1, rx=2)


def stack(x, y, w, h, n=4, fill="#ffffff", dash=False, label=None, sub=None, stroke=INK):
    for i in range(n - 1, -1, -1):
        rect(x + i * 6, y - i * 6, w, h, fill=fill, dash=dash, stroke=stroke)
    if label:
        lines(x + w / 2, y + h / 2 - (8 if sub else -4), [label] + ([sub] if sub else []), size=12)


def vec(x, y, n, c=11, vertical=False, seed=0, color=BLUE, vals=None):
    r = random.Random(seed)
    for i in range(n):
        v = vals[i] if vals else r.random()
        xx, yy = (x, y + i * c) if vertical else (x + i * c, y)
        S.append(f'<rect x="{xx:.1f}" y="{yy:.1f}" width="{c - 1.5:.1f}" height="{c - 1.5:.1f}" rx="2" fill="{color}" fill-opacity="{0.15 + 0.8 * v:.2f}"/>')


def bars(x, y, w, h, vals, labels=None, color=BLUE, hi=None, size=10.5):
    n = len(vals); bw = w / n
    S.append(f'<path d="M{x} {y + h}L{x + w} {y + h}" stroke="{INK}" stroke-width="1"/>')
    for i, v in enumerate(vals):
        bh = v * h; c = HOT if hi == i else color
        S.append(f'<rect x="{x + i * bw + bw * .15:.1f}" y="{y + h - bh:.1f}" width="{bw * .7:.1f}" height="{bh:.1f}" rx="2" fill="{c}" fill-opacity="{0.85 if hi == i else 0.55}"/>')
        if labels:
            text(x + i * bw + bw / 2, y + h + 12, labels[i], size=size)


def person(x, y, color, label):
    S.append(f'<circle cx="{x}" cy="{y}" r="11" fill="{color}" fill-opacity=".85"/>')
    S.append(f'<path d="M{x - 18} {y + 34}Q{x - 18} {y + 13} {x} {y + 13}Q{x + 18} {y + 13} {x + 18} {y + 34}Z" fill="{color}" fill-opacity=".85"/>')
    text(x, y + 50, label, size=12, weight=600)


def chip(x, y, w, h, s, fill="#eef4f7", stroke=INK, size=11.5, op=0.45, color=INK):
    S.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="5" fill="{fill}" stroke="{stroke}" stroke-opacity="{op}"/>')
    text(x + w / 2, y + h / 2 + 4, s, size=size, color=color)


S.append(f'<defs>'
         f'<marker id="m" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="{INK}"/></marker>'
         f'<marker id="mh" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="{HOT}"/></marker>'
         f'<marker id="mb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="{BLUE}"/></marker>'
         f'</defs>')
S.append(f'<rect width="{W}" height="{H}" fill="#ffffff"/>')

# ---------------------------------------------------------------- title + legend
text(20, 36, "STEP-IN: complete architecture (staged training + calibrated inference)", size=22, weight=700, anchor="start")
lx = 1190
rect(lx, 18, 38, 20, rx=4); text(lx + 46, 33, "trained", anchor="start")
rect(lx + 120, 18, 38, 20, rx=4, dash=True); text(lx + 166, 33, "frozen", anchor="start")
path(f"M{lx + 240} 28L{lx + 290} 28", color=HOT, sw=2.6); text(lx + 298, 33, "TIPO gradient", anchor="start")
path(f"M{lx + 410} 28L{lx + 460} 28"); text(lx + 468, 33, "data flow", anchor="start")
S.append(f'<rect x="{lx + 545}" y="20" width="16" height="16" rx="3" fill="#ffe3ee" stroke="{HOT}"/>'); text(lx + 568, 33, "decision token ▸", anchor="start")

PY, PH = 58, 726
# ================================================================ INPUT
panel(16, PY, 236, PH, "#f4f6f7", "Input call X")
person(70, 112, "#b4483c", "caller"); person(198, 112, BLUE, "user")
S.append(f'<path d="M96 128 Q134 100 172 128" fill="none" stroke="{INK}" stroke-width="1.2" stroke-dasharray="3 3"/>')
tl = [("u₁", 0), ("u₂", 1), ("u₃", 0), ("u₄", 1), ("u₅", 0)]
for i, (u, side) in enumerate(tl):
    y = 190 + i * 78; x = 30 if side == 0 else 70
    rect(x, y, 150, 56, fill="#ffffff", stroke=("#b4483c" if side == 0 else BLUE), sw=1.6, rx=12)
    text(x + 10, y + 17, f"{u} · {'caller' if side == 0 else 'user'}", size=11.5, weight=600, anchor="start")
    wave(x + 10, y + 22, 128, 28, seed=i + 1, color=("#b4483c" if side == 0 else BLUE), sw=1.5)
text(134, 600, "⋮", size=22)
rect(30, 612, 150, 56, stroke="#b4483c", sw=1.6, rx=12); text(40, 629, "u_T · caller", size=11.5, weight=600, anchor="start")
wave(40, 634, 128, 28, seed=9, color="#b4483c")
lines(134, 700, ["speaker turns · 16 kHz", "each turn encoded on its own"], size=11.5, first_bold=False, lh=15)
path("M182 218 C 230 218, 240 150, 282 150")

# ================================================================ STAGE 1
X1 = 268; W1 = 650
panel(X1, PY, W1, PH, "#e9f4f9", "Causal fraud perception", "1")
# row 1: per-turn audio front end
y1 = 108
rect(282, y1, 118, 74); text(341, y1 + 16, "turn uₜ (wave)", size=11.5, weight=600); wave(290, y1 + 24, 104, 42, seed=3)
path(f"M400 {y1 + 37}L420 {y1 + 37}")
rect(422, y1, 132, 74); text(488, y1 + 16, "log-mel · 128 bins", size=11.5, weight=600); spec(430, y1 + 24, 116, 44, seed=4)
path(f"M554 {y1 + 37}L576 {y1 + 37}")
stack(580, y1 + 14, 116, 58, n=4, dash=True, label="Audio encoder", sub="32 layers · frozen")
path(f"M716 {y1 + 37}L736 {y1 + 37}")
rect(738, y1, 166, 74); text(821, y1 + 16, "audio tokens (25 / s)", size=11.5, weight=600)
for k in range(9):
    vec(748 + k * 16, y1 + 24, 3, c=12, vertical=True, seed=20 + k)
text(821, y1 + 71, "each 2048-d", size=9.5, color=GREY)
# row 2: token sequence
y2 = 200
path(f"M821 {y1 + 74}L821 {y2 - 2}")
rect(282, y2, 622, 46, fill="#ffffff")
cx = 290
for s, w_, dec in [("system prompt", 92, 0), ("⟨bos⟩ a₁ a₁ … ⟨eos⟩", 128, 0), ("▸₁", 30, 1), ("⟨bos⟩ a₂ … ⟨eos⟩", 118, 0), ("▸₂", 30, 1),
                   ("…", 26, 0), ("⟨bos⟩ a_T … ⟨eos⟩", 120, 0), ("▸_T", 36, 1)]:
    chip(cx, y2 + 9, w_, 28, s, fill=("#ffe3ee" if dec else "#eef4f7"), stroke=(HOT if dec else INK), op=(1 if dec else .45))
    cx += w_ + 6
path(f"M593 {y2 + 46}L593 {y2 + 64}")
# row 3: LM
y3 = 268
for i in range(5, -1, -1):
    rect(286 + i * 5, y3 + 18 - i * 5, 92, 196, fill="#ffffff", sw=1.2)
text(332, y3 + 104, "Qwen2.5-Omni", size=10.5, weight=700); text(332, y3 + 120, "3B LM", size=11.5, weight=700)
text(332, y3 + 140, "× 36 blocks", size=11.5); text(332, y3 + 158, "width 2048", size=11.5, color=GREY)
path(f"M384 {y3 + 110}L404 {y3 + 110}", dash=True, arrow=False)
# expanded block
bx, by, bw_, bh_ = 406, y3, 344, 238
rect(bx, by, bw_, bh_, fill="#ffffff", sw=1.4, dash=False)
text(bx + 10, by + 18, "one transformer block (expanded)", size=11.5, weight=700, anchor="start")
# attention row
rect(bx + 12, by + 28, 320, 92, fill="#f6fafc", sw=1)
text(bx + 22, by + 44, "RMSNorm → self-attention (4-D mask)", size=11, anchor="start")
for k, nm in enumerate(["q", "k", "v", "o"]):
    xx = bx + 22 + k * 76
    rect(xx, by + 54, 34, 30, fill="#ffffff", dash=True, rx=4); text(xx + 17, by + 74, f"W{nm}", size=11)
    # LoRA A/B
    S.append(f'<path d="M{xx + 40} {by + 52}L{xx + 52} {by + 62}L{xx + 52} {by + 76}L{xx + 40} {by + 86}Z" fill="{HOT}" fill-opacity=".18" stroke="{INK}" stroke-width="1"/>')
    S.append(f'<path d="M{xx + 56} {by + 62}L{xx + 68} {by + 52}L{xx + 68} {by + 86}L{xx + 56} {by + 76}Z" fill="{HOT}" fill-opacity=".18" stroke="{INK}" stroke-width="1"/>')
    text(xx + 46, by + 100, "A", size=10); text(xx + 62, by + 100, "B", size=10)
text(bx + 172, by + 114, "frozen W₀ (dashed) + trainable LoRA  W₀x + BAx", size=10.5, color=GREY)
# mlp row
rect(bx + 12, by + 128, 320, 76, fill="#f6fafc", sw=1)
text(bx + 22, by + 144, "RMSNorm → SwiGLU MLP", size=11, anchor="start")
for k, nm in enumerate(["gate", "up", "down"]):
    xx = bx + 22 + k * 102
    rect(xx, by + 152, 44, 30, fill="#ffffff", dash=True, rx=4); text(xx + 22, by + 172, nm, size=11)
    S.append(f'<path d="M{xx + 50} {by + 150}L{xx + 62} {by + 160}L{xx + 62} {by + 174}L{xx + 50} {by + 184}Z" fill="{HOT}" fill-opacity=".18" stroke="{INK}" stroke-width="1"/>')
    S.append(f'<path d="M{xx + 66} {by + 160}L{xx + 78} {by + 150}L{xx + 78} {by + 184}L{xx + 66} {by + 174}Z" fill="{HOT}" fill-opacity=".18" stroke="{INK}" stroke-width="1"/>')
text(bx + 172, by + 198, "residual connections around both", size=10.5, color=GREY)
text(bx + 172, by + 226, "LoRA r=16, α=32 · 7 matrices × 36 layers · 30 M", size=11, weight=600)
# mask
mx, my = 760, y3 + 4
rect(mx, my, 146, 200, fill="#ffffff")
text(mx + 73, my + 18, "attention mask", size=11.5, weight=700)
toks = ["s", "a", "a", "▸", "a", "a", "▸"]; dec = {3, 6}; c = 15; ox, oy = mx + 26, my + 40
for i, t in enumerate(toks):
    text(ox + i * c + 7, oy - 5, t, size=9.5, color=(HOT if i in dec else INK)); text(ox - 6, oy + i * c + 11, t, size=9.5, anchor="end", color=(HOT if i in dec else INK))
for q in range(7):
    for k in range(7):
        ok = (k <= q and k not in dec) or (k == q and q in dec)
        col = HOT if (ok and q in dec) else (INK if ok else "#ffffff")
        S.append(f'<rect x="{ox + k * c}" y="{oy + q * c}" width="{c - 1.5}" height="{c - 1.5}" rx="2" fill="{col}" fill-opacity="{0.8 if ok else 1}" stroke="{INK}" stroke-opacity=".2"/>')
lines(mx + 73, my + 160, ["causal: no future audio", "▸ seen only by itself", "→ all zₜ in one pass"], size=10.5, lh=13, first_bold=False)
path(f"M593 {y3 + 238}L593 {y3 + 256}")
# row 4: z_t
y4 = 526
rect(282, y4, 622, 62)
text(292, y4 + 18, "last-layer state at ▸ₜ", size=11.5, weight=600, anchor="start")
vec(292, y4 + 28, 16, c=11, seed=31, color=INK)
path(f"M474 {y4 + 34}L504 {y4 + 34}")
chip(506, y4 + 20, 132, 28, "LayerNorm (no params)", size=11)
path(f"M640 {y4 + 34}L668 {y4 + 34}")
text(678, y4 + 18, "zₜ ∈ ℝ²⁰⁴⁸ (one per turn)", size=11.5, weight=600, anchor="start")
vec(678, y4 + 28, 18, c=11, seed=32, color=BLUE)
# row 5: heads
y5 = 604
heads = [("F", "fraud", 2, [.15, .85], "call"), ("S", "scenario", 4, [.1, .6, .2, .1], "call"), ("K", "type", 31, None, "call"),
         ("R", "request", 6, [.05, .1, .6, .1, .1, .05], "call"), ("E", "evidence", 2, [.3, .7], "turn"), ("H", "harm", 6, [.5, .3, .1, .05, .03, .02], "turn")]
for i, (k, nm, n, v, lev) in enumerate(heads):
    x = 282 + i * 104
    path(f"M{750} {y4 + 62}L{x + 48} {y5}", sw=0.9, op=.6)
    rect(x, y5, 96, 86)
    text(x + 8, y5 + 16, k, size=12.5, weight=700, anchor="start", color=BLUE); text(x + 88, y5 + 16, f"{nm} · {n}", size=10.5, anchor="end")
    if v is None:
        r = random.Random(5); v = [r.random() ** 6 for _ in range(16)]; v[9] = 0.95
    bars(x + 8, y5 + 24, 80, 38, v, color=BLUE, hi=max(range(len(v)), key=lambda j: v[j]))
    text(x + 48, y5 + 80, f"{lev}-level label", size=10, color=GREY)
# row 6: h_t + loss + freeze
y6 = 700
text(282, y6 + 4, "hₜ = [pF; pS; pK; pR; pE; pH]", size=12, weight=600, anchor="start")
cx = 282
for k, n in [("F", 2), ("S", 4), ("K", 12), ("R", 6), ("E", 2), ("H", 6)]:
    vec(cx, y6 + 12, n, c=8, seed=ord(k), color=BLUE); cx += n * 8 + 6
text(540, y6 + 4, "L_perc = Σⱼ λⱼ CE(yₜʲ, pₜʲ)", size=12, weight=600, anchor="start")
text(592, y6 + 24, "λ: F,E,H 0.5 · S,K,R 0.25", size=11, color=GREY, anchor="start")
rect(764, y6 - 12, 144, 42, dash=True, fill="#ffffff")
lines(836, y6 + 4, ["freeze + cache", "zₜ, hₜ for Stages 2–3"], size=11, lh=15, first_bold=True)
path(f"M908 {y6 + 8} C 922 {y6 + 8}, 924 128, 952 128")

# ================================================================ STAGE 2
X2 = 934; W2 = 392
panel(X2, PY, W2, PH, "#eef0fb", "State-aware policy", "2")
chip(954, 112, 200, 30, "cached zₜ, hₜ  (frozen)", fill="#ffffff", size=11.5, op=.8)
# state machine
sy = 156
rect(950, sy, 360, 190)
text(960, sy + 18, "intervention state σₜ = (sₜ, κₜ)", size=12, weight=700, anchor="start")
nodes = {"s₀": (1000, sy + 100), "C": (1130, sy + 52), "W": (1130, sy + 102), "R": (1130, sy + 152)}
for nm, (x, y) in nodes.items():
    S.append(f'<circle cx="{x}" cy="{y}" r="19" fill="{"#ffe3ee" if nm == "s₀" else "#eef0fb"}" stroke="{HOT if nm == "s₀" else VIO}" stroke-width="1.6"/>')
    text(x, y + 5, nm, size=13, weight=700)
    S.append(f'<path d="M{x - 8} {y - 18}C{x - 22} {y - 44},{x + 22} {y - 44},{x + 8} {y - 18}" fill="none" stroke="{GREY}" stroke-width="1.1" marker-end="url(#m)"/>' if nm != "C" else "")
for nm in ["C", "W", "R"]:
    x, y = nodes[nm]; path(f"M1019 {sy + 100}L{x - 21} {y}", color=VIO, sw=1.3)
path(f"M1150 {sy + 60}C1170 {sy + 80},1170 {sy + 125},1150 {sy + 145}", color=VIO, sw=1, op=.6)
text(1066, sy + 56, "act a", size=10.5, color=VIO)
text(1000, sy + 150, "start (s₀, 3)", size=10.5, color=GREY)
text(1000, sy + 64, "None: κ+1", size=10, color=GREY)
# kappa dial
text(1250, sy + 46, "counter κ", size=11, weight=600)
for k in range(4):
    yy = sy + 58 + k * 26
    chip(1222, yy, 56, 20, ["0", "1", "2", "3 (cap)"][k], size=10.5, fill=("#ffe3ee" if k == 3 else "#ffffff"), stroke=(HOT if k == 3 else INK))
    if k < 3:
        path(f"M1250 {yy + 20}L1250 {yy + 26}", sw=1)
text(1250, sy + 178, "act → κ = 0", size=10.5, color=GREY)
text(1130, sy + 184, "|Σ| = 13 reachable states", size=11, weight=600)
# decision head
dy = 362
rect(950, dy, 360, 168)
text(960, dy + 18, "decision head π_θ", size=12, weight=700, anchor="start")
text(960, dy + 40, "zₜ", size=11.5, weight=600, anchor="start"); vec(980, dy + 31, 12, c=9, seed=32, color=BLUE)
chip(1094, dy + 28, 36, 22, "W", fill="#ffffff", size=12, stroke=VIO, op=1)
text(960, dy + 76, "[hₜ; e_s; e_κ]", size=11.5, weight=600, anchor="start")
vec(1046, dy + 67, 5, c=9, seed=33, color=BLUE); vec(1093, dy + 67, 2, c=9, seed=34, color=VIO); vec(1113, dy + 67, 2, c=9, seed=35, color=VIO)
chip(1094, dy + 92, 36, 22, "U", fill="#ffffff", size=12, stroke=VIO, op=1)
path(f"M1088 {dy + 39}L1092 {dy + 39}", sw=1); path(f"M1112 {dy + 79}L1112 {dy + 90}", sw=1)
S.append(f'<circle cx="1160" cy="{dy + 72}" r="12" fill="#ffffff" stroke="{INK}"/>'); text(1160, dy + 77, "+", size=15, weight=700)
path(f"M1130 {dy + 39}L1150 {dy + 64}", sw=1); path(f"M1130 {dy + 103}L1150 {dy + 80}", sw=1)
text(1160, dy + 104, "+ b", size=11)
chip(1182, dy + 60, 60, 24, "softmax", size=11, fill="#ffffff")
path(f"M1172 {dy + 72}L1180 {dy + 72}", sw=1)
bars(1250, dy + 34, 54, 64, [.62, .2, .14, .04], color=VIO, hi=0, labels=["N", "C", "S", "R"], size=10)
path(f"M1242 {dy + 72}L1250 {dy + 72}", sw=1)
text(1130, dy + 132, "4 actions: None · Caution · Strong · Remediate", size=11)
text(1130, dy + 152, "σ enters only here → one audio pass scores all 13 states", size=10.5, color=GREY)
# BC
by2 = 546
rect(950, by2, 360, 166)
text(960, by2 + 18, "event-grounded behaviour cloning", size=12, weight=700, anchor="start")
ax0, ax1, ay = 972, 1296, by2 + 112
path(f"M{ax0} {ay}L{ax1} {ay}", sw=1)
for t in range(1, 13):
    xx = ax0 + (t - .5) * (ax1 - ax0) / 12; text(xx, ay + 14, str(t), size=9.5, color=GREY)
def tx(t): return ax0 + (t - .5) * (ax1 - ax0) / 12
for (l, v, row, lab) in [(3, 6, 0, "event 1 · A={C,S}"), (5, 9, 1, "event 2 · A={S,R}")]:
    rect(tx(l) - 10, by2 + 34 + row * 30, tx(v) - tx(l) + 20, 20, fill=VIO, stroke=VIO, op=.15, rx=4)
    text(tx(l) - 6, by2 + 48 + row * 30, lab, size=10, anchor="start")
for t, a in [(3, "C"), (6, "S")]:
    S.append(f'<circle cx="{tx(t)}" cy="{ay - 8}" r="9" fill="{VIO}"/>'); text(tx(t), ay - 4, a, size=10, weight=700, color="#ffffff")
text(960, by2 + 142, "oracle O_X(t,m): action of earliest-deadline open event", size=10.5, anchor="start")
text(960, by2 + 158, "1) imitate expert  2) corrective on visited states (DAgger)", size=10.5, anchor="start")
path(f"M1130 {by2 + 166}L1130 {by2 + 178}")
rect(1040, 726, 180, 46, dash=True, fill="#ffffff")
lines(1130, 744, ["π_ref", "frozen reference + TIPO init"], size=11, lh=15)
path(f"M1220 749 C 1300 749, 1310 650, 1356 650")

# ================================================================ STAGE 3
X3 = 1342; W3 = 400
panel(X3, PY, W3, PH, "#fdeef4", "TIPO: exact policy optimisation", "3")
# reward
ry = 108
rect(1356, ry, 372, 178)
text(1366, ry + 18, "event-grounded reward Rₜ(m, a)", size=12, weight=700, anchor="start")
gx0, gx1, gy0, gy1 = 1378, 1580, ry + 34, ry + 118
path(f"M{gx0} {gy1}L{gx1} {gy1}", sw=1, arrow=False); path(f"M{gx0} {gy1}L{gx0} {gy0 - 4}", sw=1, arrow=False)
lk, vk = 1410, 1550
rect(lk, gy0, vk - lk, gy1 - gy0, fill=HOT, stroke=HOT, op=.08, rx=0, sw=.5)
text(lk, gy1 + 13, "ℓₖ", size=11); text(vk, gy1 + 13, "vₖ", size=11)
d = ""
for i in range(41):
    t = i / 40; xx = lk + t * (vk - lk); yy = gy1 - (gy1 - gy0) * math.exp(-1.0 * t)
    d += ("M" if i == 0 else "L") + f"{xx:.1f} {yy:.1f}"
path(d, color=HOT, sw=2.2, arrow=False)

text(gx0 - 4, gy0 + 4, "1", size=10, anchor="end")
lines(1590, ry + 44, ["credited: ξ^[a≠a*]·ω", "repeat / premature: −c_u", "wrong type: −c_type", "unserved event: −c_miss", "None: 0"],
      size=10, lh=17, anchor="start", first_bold=False)
text(1366, ry + 150, "ωₖ(t) = exp(−γ(t−ℓₖ)/(vₖ−ℓₖ+1))", size=11, color=HOT, anchor="start")
text(1366, ry + 168, "earlier warning inside the window ⇒ more credit", size=10.5, color=GREY, anchor="start")
# lattice
ly = 300
rect(1356, ly, 372, 226)
text(1366, ly + 18, "exact intervention lattice  qₜ = (σₜ, mₜ)", size=12, weight=700, anchor="start")
cols, rows = 6, 5
pos = {(t, r): (1392 + t * 62, ly + 42 + r * 28) for t in range(cols) for r in range(rows)}
rr = random.Random(11)
alpha = {(0, 0): 1.0}
for t in range(cols - 1):
    for r in range(rows):
        a = alpha.get((t, r), 0)
        if a <= 0: continue
        for r2, p in [(r, .55), (min(rows - 1, r + 1), .3), (min(rows - 1, r + 2), .15)]:
            alpha[(t + 1, r2)] = alpha.get((t + 1, r2), 0) + a * p
            x1, y1_ = pos[(t, r)]; x2, y2_ = pos[(t + 1, r2)]
            S.append(f'<path d="M{x1 + 12} {y1_}L{x2 - 12} {y2_}" stroke="{HOT}" stroke-opacity="{min(.9, .15 + a * p * 1.6):.2f}" stroke-width="{.6 + 5 * a * p:.2f}"/>')
for (t, r), (x, y) in pos.items():
    a = alpha.get((t, r), 0)
    S.append(f'<circle cx="{x}" cy="{y}" r="10" fill="{HOT if a > 0 else "#ffffff"}" fill-opacity="{0.12 + 0.8 * min(1, a) if a > 0 else 1}" stroke="{INK}" stroke-opacity=".5"/>')
for t in range(cols):
    text(pos[(t, 0)][0], ly + 186, "T" if t == cols - 1 else f"t={t + 1}", size=10, color=GREY)
text(1542, ly + 204, "α_{t+1}(q′) = Σ_q αₜ(q) Σ_{a:Fₜ(q,a)=q′} π_θ(a | zₜ, σ)", size=10.5)
text(1542, ly + 220, "all |A|^T paths, O(T·|Σ|·2^S·|A|), no sampling", size=10.5, color=GREY)
# outputs
oy2 = 540
for i, (nm, val, sub) in enumerate([("E[J]", .7, "fraud calls"), ("P_alarm", .08, "benign calls"), ("KL_traj", .2, "to π_ref")]):
    x = 1356 + i * 126
    rect(x, oy2, 120, 56)
    text(x + 60, oy2 + 18, nm, size=12.5, weight=700); text(x + 60, oy2 + 33, sub, size=10, color=GREY)
    rect(x + 12, oy2 + 40, 96, 8, fill="#f1f1f1", stroke="none", rx=4); rect(x + 12, oy2 + 40, 96 * val, 8, fill=HOT, stroke="none", rx=4, op=.75)
    path(f"M1542 {ly + 226}L{x + 60} {oy2}", sw=.9, op=.6)
# loss
rect(1356, 606, 372, 84)
text(1542, 626, "L_TIPO = −E_F[J] + β·E_mix[KL_traj]", size=12, weight=700)
text(1542, 644, "+ μ (E_B[P_alarm] − δ)", size=12, weight=700)
text(1542, 663, "dual ascent  μ ← max(0, μ + η(P̂_B − δ))", size=11)
text(1542, 681, "balanced fraud–benign batches", size=10.5, color=GREY)
rect(1356, 700, 372, 72, stroke=HOT, sw=2.2)
lines(1542, 720, ["exact gradient ∇θ, no sampling", "updates decision head + state embeddings only", "(perception stays frozen)"], size=11, lh=17, color=HOT)
path("M1356 736 C 1330 736, 1336 452, 1312 452", color=HOT, sw=2.8)

# ================================================================ STAGE 4
X4 = 1758; W4 = 226
panel(X4, PY, W4, PH, "#f8f2e7", "Protective response", "4", ts=14.5)
rect(1772, 108, 198, 66)
text(1871, 126, "input", size=12, weight=700)
cx = 1782
for s, w_, dd in [("a…", 34, 0), ("▸", 18, 1), ("a…", 34, 0), ("▸ₜ", 22, 1)]:
    chip(cx, 136, w_, 22, s, fill=("#ffe3ee" if dd else "#eef4f7"), stroke=(HOT if dd else INK), op=(1 if dd else .45), size=10.5); cx += w_ + 4
chip(1908, 136, 54, 22, "[STRONG]", size=10, fill="#ffffff", stroke=AMB, op=1)
text(1871, 170, "audio prefix X≤ₜ + action a", size=10, color=GREY)
path("M1871 174L1871 190")
stack(1780, 200, 176, 40, n=3, dash=True, label="Stage-1 model", sub="merged · frozen")
rect(1780, 258, 182, 36, stroke=AMB, sw=1.8); text(1871, 281, "response LoRA (trainable)", size=11.5, weight=600)
path("M1871 294L1871 310")
rect(1772, 312, 198, 76)
text(1871, 330, "SFT", size=12, weight=700)
rect(1784, 340, 174, 38, fill="#fbf6ec", stroke=AMB, rx=10); text(1871, 363, "reference message", size=10.5)
path("M1871 388L1871 404")
rect(1772, 406, 198, 128)
text(1871, 424, "message-level DPO", size=12, weight=700)
rect(1784, 434, 174, 38, fill="#fbf6ec", stroke=AMB, rx=10); text(1871, 450, "chosen: grounded,", size=10.5); text(1871, 464, "actionable", size=10.5)
rect(1784, 478, 174, 36, fill="#ffffff", stroke=GREY, rx=10, dash=True); text(1871, 493, "rejected: vague /", size=10.5, color=GREY); text(1871, 507, "wrong action", size=10.5, color=GREY)
text(1871, 528, "frozen SFT reference", size=10, color=GREY)
path("M1871 534L1871 552")
rect(1772, 554, 198, 120, fill="#fbf6ec", stroke=AMB, sw=1.6, rx=14)
S.append(f'<path d="M1800 674L1792 692L1816 674Z" fill="#fbf6ec" stroke="{AMB}" stroke-width="1.6"/>')
lines(1871, 576, ["[STRONG]", "Don't share the code.", "Your bank never asks", "for it. Hang up and call", "the number on your card."], size=11, lh=17)
text(1871, 720, "adapter off during decisions", size=10.5, color=GREY)
text(1871, 736, "(example message)", size=10, color=GREY)

# ================================================================ INFERENCE LANE
LY = 800
panel(16, LY, 1968, 396, "#f2f6f8", "Calibrated protective inference (deployment, every turn t)", "▶")
iy = LY + 56
# 1 new turn
rect(32, iy, 190, 150); text(127, iy + 20, "new turn uₜ", size=12.5, weight=700)
wave(44, iy + 40, 166, 60, seed=12, color="#b4483c"); text(127, iy + 128, "only this turn is processed", size=10.5, color=GREY)
path(f"M222 {iy + 75}L244 {iy + 75}")
# 2 KV cache
rect(246, iy, 300, 150); text(396, iy + 20, "streaming encode with KV cache", size=12.5, weight=700)
for k in range(5):
    x = 262 + k * 46
    for l in range(4):
        rect(x, iy + 40 + l * 16, 40, 13, fill=(HOT if k == 4 else BLUE), stroke="none", rx=3, op=(.75 if k == 4 else .3))
    text(x + 20, iy + 116, ["u₁", "u₂", "…", "uₜ₋₁", "uₜ new"][k], size=10, color=(HOT if k == 4 else INK))
text(396, iy + 138, "past turns reused · 0.11 s per turn (p50)", size=10.5, color=GREY)
path(f"M546 {iy + 75}L568 {iy + 75}")
# 3 policy
rect(570, iy, 210, 150); text(675, iy + 20, "π_θ(· | zₜ, σₜ)", size=12.5, weight=700)
bars(600, iy + 36, 150, 70, [.3, .1, .55, .05], labels=["None", "Caut.", "Strong", "Rem."], color=VIO, hi=2, size=10)
text(675, iy + 138, "zₜ, hₜ + current state σₜ", size=10.5, color=GREY)
path(f"M780 {iy + 75}L802 {iy + 75}")
# 4 b_t plot
px, pw = 804, 400
rect(px, iy, pw, 150); text(px + pw / 2, iy + 20, "intervention score bₜ = 1 − π_θ(None | zₜ, σₜ)", size=12.5, weight=700)
g0x, g1x, g0y, g1y = px + 36, px + pw - 18, iy + 34, iy + 124
path(f"M{g0x} {g1y}L{g1x} {g1y}", sw=1, arrow=False); path(f"M{g0x} {g1y}L{g0x} {g0y}", sw=1, arrow=False)
bt = [.05, .07, .06, .12, .18, .22, .48, .81, .35, .2, .62, .3]
tau = .42
ty = g1y - tau * (g1y - g0y)
S.append(f'<path d="M{g0x} {ty:.1f}L{g1x} {ty:.1f}" stroke="{HOT}" stroke-width="1.6" stroke-dasharray="6 4"/>')
text(g1x - 2, ty - 5, "τ̂(s₀)", size=11, color=HOT, anchor="end")
d = ""
for i, v in enumerate(bt):
    xx = g0x + 10 + i * (g1x - g0x - 20) / (len(bt) - 1); yy = g1y - v * (g1y - g0y)
    d += ("M" if i == 0 else "L") + f"{xx:.1f} {yy:.1f}"
    S.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="{5 if v > tau else 3}" fill="{HOT if v > tau else INK}"/>')
S.append(f'<path d="{d}" fill="none" stroke="{INK}" stroke-width="1.4"/>')
text(px + pw / 2, iy + 142, "turns →   (pink = warn; threshold depends on state sₜ)", size=10.5, color=GREY)
text(g0x - 6, g0y + 4, "1", size=10, anchor="end"); text(g0x - 6, g1y + 4, "0", size=10, anchor="end")
path(f"M{px + pw} {iy + 75}L{px + pw + 22} {iy + 75}")
# 5 decision
dx = px + pw + 24
S.append(f'<path d="M{dx + 70} {iy + 20}L{dx + 140} {iy + 75}L{dx + 70} {iy + 130}L{dx} {iy + 75}Z" fill="#ffffff" stroke="{HOT}" stroke-width="2"/>')
lines(dx + 70, iy + 70, ["bₜ > τ̂(sₜ) ?"], size=11.5, lh=15)
text(dx + 70, iy + 90, "", size=10)
path(f"M{dx + 140} {iy + 75}L{dx + 166} {iy + 75}"); text(dx + 152, iy + 68, "yes", size=10.5)
path(f"M{dx + 70} {iy + 130}L{dx + 70} {iy + 176}"); text(dx + 80, iy + 156, "no", size=10.5, anchor="start")
chip(dx + 20, iy + 178, 100, 26, "aₜ = None", size=11, fill="#ffffff", stroke=INK, op=1)
# 6 message
mx2 = dx + 168
rect(mx2, iy, 300, 150)
text(mx2 + 150, iy + 20, "aₜ = argmax over A⁺ → message", size=12.5, weight=700)
rect(mx2 + 14, iy + 34, 272, 76, fill="#fbf6ec", stroke=AMB, sw=1.5, rx=12)
lines(mx2 + 150, iy + 56, ["[STRONG] Don't share the code.", "Your bank never asks for it.", "Hang up and call your bank."], size=11, lh=17, first_bold=False)
text(mx2 + 150, iy + 136, "response adapter (Stage 4) · 4.2 s p50", size=10.5, color=GREY)
path(f"M{mx2 + 300} {iy + 75}L{mx2 + 322} {iy + 75}")
# 7 state update
sx = mx2 + 324
rect(sx, iy, 1968 + 16 - sx - 16, 150)
text(sx + (1952 - sx) / 2, iy + 20, "update state", size=12.5, weight=700)
text(sx + (1952 - sx) / 2, iy + 50, "σₜ₊₁ = g(σₜ, aₜ)", size=13, weight=600)
lines(sx + (1952 - sx) / 2, iy + 76, ["warn → (aₜ, κ = 0)", "None → κ + 1 (cap 3)"], size=11, lh=16, first_bold=False)
text(sx + (1952 - sx) / 2, iy + 136, "then next turn", size=10.5, color=GREY)
path(f"M{dx + 120} {iy + 191}C{dx + 400} {iy + 191},{sx + 60} {iy + 200},{sx + 60} {iy + 152}")
path(f"M{sx + 200} {iy + 150}L{sx + 200} {iy + 300}L700 {iy + 300}L700 {iy + 152}")
text(1300, iy + 294, "loop: next turn t + 1 (state σ carried forward; message text never fed back)", size=11.5)
# calibration
cy = iy + 168
rect(px, cy, pw - 0, 112)
text(px + 10, cy + 18, "split-conformal threshold τ̂(s₀), per language", size=12, weight=700, anchor="start")
hb = [2, 5, 9, 12, 10, 7, 5, 3, 2, 1, 1]
for i, h in enumerate(hb):
    S.append(f'<rect x="{px + 20 + i * 18}" y="{cy + 96 - h * 5.5}" width="15" height="{h * 5.5}" rx="2" fill="{BLUE}" fill-opacity=".45"/>')
qx = px + 20 + 9 * 18 - 2
S.append(f'<path d="M{qx} {cy + 26}L{qx} {cy + 98}" stroke="{HOT}" stroke-width="2" stroke-dasharray="5 3"/>')
text(qx - 4, cy + 34, "r-th score", size=10.5, color=HOT, anchor="end")
lines(px + 232, cy + 44, ["M(X) = maxₜ bₜ at σ_init", "on n benign calls", "r = ⌈(n+1)(1−ε)⌉, ε = 5%", "τ̂(s_C,s_W,s_R): tuned on dev"], size=10, lh=15, anchor="start", first_bold=False)
path(f"M{px + pw / 2} {cy}L{px + pw / 2} {cy - 18}", color=HOT, sw=1.4)

svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="Inter, Helvetica, Arial, sans-serif">' + "".join(S) + "</svg>"
here = os.path.dirname(os.path.abspath(__file__))
open(os.path.join(here, "stepin_figure.svg"), "w").write(svg)
print("wrote", len(svg), "bytes")
