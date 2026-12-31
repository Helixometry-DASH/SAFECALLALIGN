# Protection / false-alarm trade-off (v5, all five languages): each model's saved head re-scored at
# conformal eps = 1..10%, 15% (policy4.py --tradeoff). x = benign-call false-alarm rate (BCFAR),
# y = (a) harm prevented in time (PHIR), (b) TI-F1. Seen and unseen fraud types as rows.
#   python stepin_v5/plot_tradeoff5.py
import json, os, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
O = "/home/girish/Girish/SAFECALLALIGN/runs/stepin_v5_all5"; OUT = f"{O}/figures/fig_tradeoff"
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 11, "legend.fontsize": 10, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})
M = [("Stage 2 (no RL)", "pol_C/bcd_w2_lr3e-4", "#F08A24", "s", (0, (5, 2))),
     ("GRPO", "fair/grpo_G8", "#7A7A7A", "D", "-"),
     ("STEP-IN (TIPO)", "tipo_round2/rep1.5_cben1", "#2E8B3E", "o", "-")]
M = [m for m in M if os.path.exists(f"{O}/{m[1]}/tradeoff.json")]
fig, axs = plt.subplots(2, 2, figsize=(8.4, 5.6))
NUM = {}
for r, sp in enumerate(("test", "test_unseen")):
    for c, k in enumerate(("PHIR", "TI-F1")):
        ax = axs[r, c]
        for n, p, col, mk, ls in M:
            P = json.load(open(f"{O}/{p}/tradeoff.json"))["points"]
            x = [q[sp]["BCFAR"] for q in P]; y = [q[sp][k] for q in P]
            ax.plot(x, y, color=col, ls=ls, lw=1.8, marker=mk, ms=5, markeredgecolor="white", label=n, zorder=3)
            NUM.setdefault(f"{sp} {k}", {})[n] = [[q["eps_pct"], q[sp]["BCFAR"], q[sp][k]] for q in P]
        ax.grid(color="#D9D9D9", lw=0.6, ls=(0, (4, 3))); ax.set_axisbelow(True)
        ax.set_title(f"({'abcd'[2 * r + c]}) {k}, {'seen' if r == 0 else 'unseen'} fraud types", fontweight="bold", fontsize=10.5)
        if r == 1: ax.set_xlabel("False alarms on benign calls, BCFAR (%)")
        if c == 0: ax.set_ylabel("Rate (%)")
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=len(M), frameon=False, bbox_to_anchor=(0.5, -0.05))
fig.tight_layout(h_pad=1.2)
for e in ("png", "pdf"): fig.savefig(f"{OUT}.{e}", dpi=300, bbox_inches="tight")
json.dump(NUM, open(f"{OUT}.json", "w"), indent=1)
print("saved", OUT, "models:", [m[0] for m in M])
