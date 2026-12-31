# TIR vs BCFAR over operating points eps = 1..10% (conformal tau(s0) on the calibration calls), seen and unseen test.
import json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
O = "/home/girish/Girish/SAFECALLALIGN/runs/stepin_v4_en"
S = [("STEP-IN (TIPO)", "pol_C/tipo_after_tdpo_m1", "#2E6FBA", "o"), ("C-GRPO (G=8)", "pol_C/cgrpo_G8", "#D9822B", "s")]
PREV = {"test": (1.23, 89.95), "test_unseen": (3.57, 88.35)}          # previous best model, its own operating point
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.7), sharey=False)
for ax, (split, title) in zip(axs, (("test", "Seen test"), ("test_unseen", "Unseen test"))):
    for name, run, col, mk in S:
        P = [p for p in json.load(open(f"{O}/{run}/tradeoff.json"))["points"] if p["eps_pct"] <= 10]
        x = [p[split]["BCFAR"] for p in P]; y = [p[split]["TIR"] for p in P]
        ax.plot(x, y, color=col, lw=1.6, marker=mk, ms=4.5, markeredgecolor="white", markeredgewidth=0.8, label=name, zorder=3)
        for p in P:
            off = {1: (6, 4), 5: (-2, 7), 10: (-14, 7)}
            if p["eps_pct"] in off and name.startswith("STEP"):
                ax.annotate(f"ε={p['eps_pct']}%", (p[split]["BCFAR"], p[split]["TIR"]), textcoords="offset points", xytext=off[p["eps_pct"]], fontsize=7, color="#444444")
    px, py = PREV[split]
    ax.plot(px, py, marker="*", ms=11, color="#6B6B6B", markerfacecolor="none", markeredgewidth=1.2, linestyle="none", label="Previous best model", zorder=4)
    ax.set_title(title, fontsize=9); ax.set_xlabel("BCFAR (%) ↓"); ax.grid(color="#E6E6E6", lw=0.6); ax.set_axisbelow(True)
axs[0].set_ylabel("TIR (%) ↑")
axs[0].legend(frameon=False, fontsize=7.5, loc="lower right")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(f"{O}/figures/tradeoff_tir_bcfar.{ext}", dpi=300)
print("saved")
