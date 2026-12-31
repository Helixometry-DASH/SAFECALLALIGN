# The two existing figures side by side, unchanged in content and style (except: no grid, larger text):
#  left  = curve/gradient_direction_vs_G_v5   (stepin_v5/plot_graddir.py)
#  right = figures/convergence_opt_a           (stepin_v5/plot_convergence5a.py)
#   python stepin_v5/plot_tipo_pair5_en.py   (ENGLISH ONLY: data from runs/stepin_v5_en/fig4/run.sh)
import json, glob, os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.ticker
O = "/home/girish/Girish/SAFECALLALIGN/runs/stepin_v5_en/fig4"; OUT = f"{O}/tipo_grad_conv_en"
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 15, "legend.fontsize": 13.5, "xtick.labelsize": 14.5,
                     "ytick.labelsize": 14.5, "pdf.fonttype": 42})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.3))
# left: exactly plot_graddir.py
R = [r for f in glob.glob(f"{O}/gradvar/*_mu0.json") for r in json.load(open(f))["rows"] if r["mu"] == 0.0]
for n, m, c, mk, ls in (("Sampled TIPO", "stipo", "#2563EB", "s", (0, (5, 2))), ("GRPO", "grpo", "#7A7A7A", "D", (0, (1.2, 1.6)))):
    G, y = zip(*[(r["G"], r["cos_exact"]) for r in sorted(R, key=lambda r: r["G"]) if r["method"] == m])
    a1.plot(G, y, color=c, ls=ls, lw=1.8, marker=mk, ms=5.5, markeredgecolor="white", label=n, zorder=3)
a1.axhline(1.0, color="#2E8B3E", lw=2.0, label="TIPO", zorder=4)
a1.set_xscale("log", base=2); a1.set_xticks([2, 4, 8, 16, 32, 64]); a1.set_xticklabels([2, 4, 8, 16, 32, 64]); a1.minorticks_off()
a1.set_ylim(min(0.35, min(r["cos_exact"] for r in R) - 0.05), 1.03)
a1.legend(frameon=True, facecolor="white", edgecolor="#E5E7EB", framealpha=1, loc="lower right")
# right: exactly plot_convergence5a.py
J0 = None
for m, lab, col in (("tipo", "TIPO", "#2E8B3E"), ("stipo8", "Sampled TIPO ($G{=}8$)", "#2563EB"), ("grpo8", "GRPO ($G{=}8$)", "#7A7A7A")):
    C = []
    for p in sorted(q for q in glob.glob(f"{O}/curve_opt/{m}_s*") if os.path.isdir(q)):
        P = [json.loads(l) for l in open(f"{p}/log.jsonl") if '"curve"' in l]
        C.append((np.array([q["upd"] for q in P]), np.array([q["J_dev_fraud"] for q in P])))
    n = min(len(c[0]) for c in C); x = C[0][0][:n]; Y = np.array([c[1][:n] for c in C])
    a2.plot(x, Y.mean(0), color=col, lw=1.8, label=lab); a2.fill_between(x, Y.min(0), Y.max(0), color=col, alpha=0.18, lw=0); J0 = Y[0, 0]
a2.set_yticks([1.6, 2.0, 2.4, 2.8]); a2.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.1f"))
a2.axhline(J0, color="#9CA3AF", lw=0.7, ls=":")
a2.annotate("Stage-2 init", (0, J0), xytext=(4, 3), textcoords="offset points", color="#59636e", fontsize=12)
a2.spines["top"].set_visible(False); a2.spines["right"].set_visible(False)
a2.legend(frameon=False, loc="lower right", title="3 seeds", title_fontsize=13.5, alignment="left")
for ax, t in ((a1, "(a)"), (a2, "(b)")): ax.text(0.5, -0.14, t, transform=ax.transAxes, ha="center", va="top", fontsize=16, fontweight="bold")
for ax in (a1, a2): ax.grid(color="#D9D9D9", lw=0.6, ls=(0, (4, 3))); ax.set_axisbelow(True)
fig.tight_layout(w_pad=2.0)
for e in ("png", "pdf"): fig.savefig(f"{OUT}.{e}", dpi=300, bbox_inches="tight")
print("saved", OUT)
