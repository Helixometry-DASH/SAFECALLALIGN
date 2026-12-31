# English-only trade-off (seen = test, unseen = test_unseen): python stepin_v5/plot_tradeoff_en.py test|test_unseen
# plot_tradeoff5.py (each model's head re-scored at conformal eps 1-15%).  Style matches tipo_grad_conv
# (large fonts, grid, bold (a)/(b) under the panels).   python stepin_v5/plot_tradeoff_unseen5.py
import json, os, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
O = "/home/girish/Girish/SAFECALLALIGN/runs/stepin_v5_en/tradeoff"; SP = __import__("sys").argv[1]; OUT = f"{O}/fig_tradeoff_{SP}_en"
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 15, "legend.fontsize": 13.5, "xtick.labelsize": 14.5,
                     "ytick.labelsize": 14.5, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
M = [("Stage 2", "stage2", "#2F6DB5", "s", (0, (5, 2))),
     ("GRPO", "grpo", "#7A7A7A", "D", "-"),
     ("STEP-IN (TIPO)", "tipo", "#2E8B3E", "o", "-")]
fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.3))
NUM = {}
for ax, k, t in zip(axs, ("PHIR", "TI-F1"), ("(a)", "(b)")):
    for n, p, col, mk, ls in M:
        P = json.load(open(f"{O}/{p}/tradeoff.json"))["points"]
        x = [q[SP]["BCFAR"] for q in P]; y = [q[SP][k] for q in P]
        ax.plot(x, y, color=col, ls=ls, lw=2.2, marker=mk, ms=7, markeredgecolor="white", label=n, zorder=3)
        NUM.setdefault(k, {})[n] = [[q["eps_pct"], q[SP]["BCFAR"], q[SP][k]] for q in P]
    ax.grid(color="#D9D9D9", lw=0.7, ls=(0, (4, 3))); ax.set_axisbelow(True)
    ax.set_xlabel("False alarms on benign calls (%)"); ax.set_ylabel(f"{k} (%)")
    ax.text(0.5, -0.30, t, transform=ax.transAxes, ha="center", va="top", fontsize=16, fontweight="bold")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.07))
fig.tight_layout(w_pad=2.0)
for e in ("png", "pdf"): fig.savefig(f"{OUT}.{e}", dpi=300, bbox_inches="tight")
json.dump(NUM, open(f"{OUT}.json", "w"), indent=1)
print("saved", OUT)
