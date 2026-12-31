# Gradient quality vs group size G at the shared init (tdpo_m1_lr1e-4), 8 batches x 32 calls, 32 repeats, mu = 0.
import json, glob, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
D = "/home/girish/Girish/SAFECALLALIGN/runs/stepin_v4_en/gradvar"; O = "/home/girish/Girish/SAFECALLALIGN/runs/stepin_v4_en/figures"
R = [r for f in glob.glob(f"{D}/*_mu0.json") for r in json.load(open(f))["rows"] if r["mu"] == 0.0]
get = lambda m, k: [(r["G"], r[k]) for r in sorted(R, key=lambda r: r["G"]) if r["method"] == m]
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 10, "axes.labelsize": 10.5, "legend.fontsize": 9, "pdf.fonttype": 42})
S = [("Sampled TIPO", "stipo", "#2563EB", "s", (0, (5, 2))), ("C-GRPO", "cgrpo_gr", "#F08A24", "^", (0, (6, 2, 1.5, 2))),
     ("GRPO", "grpo", "#7A7A7A", "D", (0, (1.2, 1.6)))]
fig, ax = plt.subplots(figsize=(4.8, 3.4))
for n, m, c, mk, ls in S:
    G, y = zip(*get(m, "cos_exact")); ax.plot(G, y, color=c, ls=ls, lw=1.8, marker=mk, ms=5.5, markeredgecolor="white", label=n, zorder=3 if m == "stipo" else 2)
ax.axhline(1.0, color="#2E8B3E", lw=2.0, label="TIPO", zorder=4)
ax.set_xscale("log", base=2); ax.set_xticks([2, 4, 8, 16, 32, 64]); ax.set_xticklabels([2, 4, 8, 16, 32, 64]); ax.minorticks_off()
ax.set_ylim(0.35, 1.03)
ax.grid(color="#D9D9D9", lw=0.6, ls=(0, (4, 3))); ax.set_axisbelow(True)
ax.legend(frameon=True, facecolor="white", edgecolor="#E5E7EB", framealpha=1, loc="lower right")
fig.tight_layout()
for ext in ("png", "pdf"): fig.savefig(f"{O}/gradient_direction_vs_G.{ext}", dpi=300, bbox_inches="tight")
print("saved")
