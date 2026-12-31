# Single-panel convergence figure: exact Dev J(theta) vs optimisation updates, TIPO vs GRPO (G=8),
# same optimised reward and Stage-2 init, 3 seeds (line = mean, band = min..max).
#   python stepin_v5/plot_convergence5a.py --runs runs/stepin_v5_all5/curve_opt --out runs/stepin_v5_all5/figures/convergence_opt_a
import argparse, glob, json, os
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ap = argparse.ArgumentParser(); ap.add_argument("--runs", required=True); ap.add_argument("--out", required=True); A = ap.parse_args()
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9.5, "axes.labelsize": 10, "legend.fontsize": 9,
                     "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
STY = {"tipo": ("TIPO", "#2E8B3E", "-"), "grpo8": ("GRPO ($G{=}8$)", "#7A7A7A", "-")}
fig, ax = plt.subplots(figsize=(4.6, 3.2)); J0 = None
for m, (lab, col, ls) in STY.items():
    C = []
    for p in sorted(q for q in glob.glob(f"{A.runs}/{m}_s*") if os.path.isdir(q)):
        P = [json.loads(l) for l in open(f"{p}/log.jsonl") if '"curve"' in l]
        C.append((np.array([q["upd"] for q in P]), np.array([q["J_dev_fraud"] for q in P])))
    n = min(len(c[0]) for c in C); x = C[0][0][:n]; Y = np.array([c[1][:n] for c in C])
    ax.plot(x, Y.mean(0), color=col, ls=ls, lw=1.8, label=lab)
    ax.fill_between(x, Y.min(0), Y.max(0), color=col, alpha=0.18, lw=0); J0 = Y[0, 0]
ax.axhline(J0, color="#9CA3AF", lw=0.7, ls=":")
ax.annotate("Stage-2 init", (0, J0), xytext=(4, 3), textcoords="offset points", color="#59636e", fontsize=7.5)

ax.legend(frameon=False, loc="lower right", title="3 seeds", title_fontsize=9, alignment="left")
fig.tight_layout()
for e in ("png", "pdf"): fig.savefig(f"{A.out}.{e}", dpi=300, bbox_inches="tight")
print("saved", A.out)
