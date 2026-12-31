# Panel (a): cosine of sampled gradients to the exact TIPO gradient vs group size G = 1..256 (v5, all languages,
# Stage-2 init, 8 batches x 32 repeats). mu = 0 unless stated (the multiplier stayed 0 in every training run).
# Data: runs/stepin_v5_all5/fig_tipo/gradvar_{stipo,grpo,drgrpo,cgrpo_gr}.json
import json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
D = "/home/girish/Girish/SAFECALLALIGN/runs/stepin_v5_all5/fig_tipo"
GS = [1, 2, 4, 8, 16, 32, 64, 128, 256]


def rows(f, m, mu=0.0):
    R = sorted((r for r in json.load(open(f"{D}/gradvar_{f}.json"))["rows"] if r["method"] == m and r["mu"] == mu), key=lambda r: r["G"])
    assert [r["G"] for r in R] == GS, (f, m, mu); return R


plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 10, "axes.labelsize": 10.5, "legend.fontsize": 8.6, "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(4.8, 3.5))
ax.axhline(1.0, color="#2E8B3E", lw=2.0, label="TIPO (exact)", zorder=2)
S = [  # label, file, method, mu, colour, marker, filled, size, linestyle
    ("Sampled TIPO", "stipo", "stipo", 0.0, "#2563EB", "s", True, 5.5, (0, (5, 2))),
    ("Dr. GRPO", "drgrpo", "drgrpo", 0.0, "#D97706", "o", False, 8.5, None),
    ("GRPO", "grpo", "grpo", 0.0, "#6B7280", "D", True, 5.0, (0, (1.2, 1.6))),
    ("C-GRPO", "cgrpo_gr", "cgrpo_gr", 1.0, "#7C3AED", "^", False, 8.5, None)]
for lab, f, m, mu, c, mk, fill, ms, ls in S:
    y = [r["cos_exact"] for r in rows(f, m, mu)]
    kw = dict(markerfacecolor=c, markeredgecolor="white") if fill else dict(markerfacecolor="none", markeredgecolor=c, markeredgewidth=1.3)
    ax.plot(GS, y, color=c, ls=ls if fill else "none", lw=1.8, marker=mk, ms=ms, label=lab, zorder=3 if fill else 4, **kw)
ax.annotate("zero gradient", xy=(1, 0.0), xytext=(1.3, -0.005), fontsize=8, color="#4B5563", va="center",
            arrowprops=dict(arrowstyle="-", color="#9CA3AF", lw=0.8))
ax.set_xscale("log", base=2); ax.set_xticks(GS); ax.set_xticklabels(GS)
ax.set_ylim(-0.04, 1.05)
# (title removed on request; the caption carries it)
ax.grid(color="#D9D9D9", lw=0.6, ls=(0, (4, 3))); ax.set_axisbelow(True)
ax.axvline(8, color="#9CA3AF", lw=0.8, ls=(0, (2, 2)))
ax.legend(frameon=True, facecolor="white", edgecolor="#E5E7EB", framealpha=1, loc="lower right")
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout()
for ext in ("png", "pdf"): fig.savefig(f"{D}/panel_a_gradient_similarity.{ext}", dpi=300, bbox_inches="tight")
g0 = [r["cos_exact"] for r in rows("grpo", "grpo")]; c0 = [r["cos_exact"] for r in rows("cgrpo_gr", "cgrpo_gr", 0.0)]
print("C-GRPO(mu=0) == GRPO:", max(abs(a - b) for a, b in zip(g0, c0)) < 1e-6)
print("saved", f"{D}/panel_a_gradient_similarity.png")
