# Inference calibration sensitivity (v5, all five languages, seen test): TIPO vs GRPO (G=8, same reward)
# re-scored at conformal eps = 1,2,3,5,7,10,15% (tradeoff.json, policy4.py --tradeoff). Line chart, one panel per
# metric (TIP, TIR, TI-F1, NID, BCFAR); BCFAR panel shows the y = eps target line.
#   python stepin_v5/plot_calib_sens5.py
import json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
O = "/home/girish/Girish/SAFECALLALIGN/runs/stepin_v5_all5"; OUT = f"{O}/figures/fig_calib_sensitivity"
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 15, "legend.fontsize": 14, "xtick.labelsize": 13.5,
                     "ytick.labelsize": 13.5, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
M = [("GRPO (G=8)", "fair/grpo_G8", "#7A7A7A", "D"),
     ("STEP-IN (TIPO)", "tipo_round2/rep1.5_cben1", "#2E8B3E", "o")]
K = [("TIP", "TIP (%) ↑"), ("TIR", "TIR (%) ↑"), ("TI-F1", "TI-F1 (%) ↑"), ("NID", "NID ↓"), ("BCFAR", "BCFAR (%) ↓")]
fig, axs = plt.subplots(1, 5, figsize=(17, 3.7))
NUM = {}
for i, (ax, (k, lab)) in enumerate(zip(axs, K)):
    for n, p, col, mk in M:
        P = json.load(open(f"{O}/{p}/tradeoff.json"))["points"]
        e = [q["eps_pct"] for q in P]; y = [q["test"][k] for q in P]
        ax.plot(e, y, color=col, lw=2.2, marker=mk, ms=7, markeredgecolor="white", label=n, zorder=3)
        NUM.setdefault(k, {})[n] = list(zip(e, y))
    if k == "BCFAR":
        ax.plot([0, 16], [0, 16], color="#9AA5B1", lw=1.3, ls=(0, (4, 3)), label=r"target $\epsilon$", zorder=2)
        ax.set_xlim(0, 16); ax.set_ylim(0, 18.5)
    ax.set_xticks([1, 5, 10, 15]); ax.set_xlabel(r"$\epsilon$ (%)"); ax.set_title(lab, fontsize=15)
    ax.grid(color="#D9D9D9", lw=0.7, ls=(0, (4, 3))); ax.set_axisbelow(True)
    ax.text(0.5, -0.33, f"({'abcde'[i]})", transform=ax.transAxes, ha="center", va="top", fontsize=16, fontweight="bold")
h, l = axs[-1].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.10))
fig.tight_layout(w_pad=1.6)
for x in ("png", "pdf"): fig.savefig(f"{OUT}.{x}", dpi=300, bbox_inches="tight")
json.dump(NUM, open(f"{OUT}.json", "w"), indent=1)
print("saved", OUT)
