# Precision vs earliness (seen test, uncalibrated rule): TIPO (optimised event reward, 3 seeds: mean +- std),
# GRPO under the SAME event reward (G = 2..32), and Stage 2. Single panel; lower NID = earlier.
import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
O = "/home/girish/Girish/SAFECALLALIGN/runs/stepin_v5_all5"
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9.5, "axes.labelsize": 10, "legend.fontsize": 8.5,
                     "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
def m(p):
    e = json.load(open(f"{p}/eval.json"))["test_uncalibrated"]; g = lambda k: e[k]["v"] if isinstance(e[k], dict) else e[k]
    return g("NID"), g("TIP")
T = np.array([m(p) for p in [f"{O}/tipo_round2/rep1.5_cben1"] + [f"{O}/tipo_round2/rep1.5_cben1_s{s}" for s in (1, 2)]])
Gs = [2, 4, 8, 16, 32]; G = np.array([m(f"{O}/fair/grpo_G{g}") for g in Gs]); S = m(f"{O}/pol_C/bcd_w2_lr3e-4")
fig, ax = plt.subplots(figsize=(4.8, 3.4))
ax.scatter(*S, s=60, marker="s", color="#F08A24", edgecolor="black", lw=0.7, label="Stage 2 (no RL)", zorder=4)
ax.scatter(G[:, 0], G[:, 1], s=40, marker="D", color="#7A7A7A", edgecolor="white", lw=0.8, label="GRPO ($G{=}2$–$32$)", zorder=4)
mx, my = T.mean(0); sx, sy = T.std(0, ddof=1)
ax.errorbar(mx, my, xerr=sx, yerr=sy, fmt="*", ms=15, color="#2E8B3E", mec="black", mew=0.7, ecolor="#2E8B3E", capsize=3, label="TIPO", zorder=5)
ax.invert_xaxis(); ax.set_xlabel("Detection delay NID (%)  $\\leftarrow$ later      earlier $\\rightarrow$")
ax.set_ylabel("Intervention precision TIP (%)")
ax.grid(color="#D9D9D9", lw=0.6, ls=(0, (4, 3))); ax.set_axisbelow(True); ax.legend(frameon=False, loc="upper right")
fig.tight_layout()
for e in ("png", "pdf"): fig.savefig(f"{O}/figures/fig_frontier_a.{e}", dpi=300, bbox_inches="tight")
print("TIPO mean NID %.2f TIP %.2f | stage2 %s | GRPO %s" % (mx, my, S, G.round(2).tolist()))
