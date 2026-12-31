# Training curves of the FINAL 5-language STEP-IN brain stage (TIPO on the end-to-end ears), same style as panel (b):
# left = exact Dev utility J per fraud call, right = Dev TI-F1 (uncalibrated rule), vs optimisation updates.
# Reads runs/stepin_v5_all5/e2e5_curve/final_s0/log.jsonl (safe to run while it trains; re-run any time).
#   envs/fraudgen/bin/python stepin_v5/plot_final_curve.py      -> e2e5_curve/final_training_curves.{png,pdf}
import json, os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = "/home/girish/Girish/SAFECALLALIGN/runs/stepin_v5_all5"; RUN = f"{R}/e2e5_curve/final_s0"; O = f"{R}/e2e5_curve"
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9.5, "axes.labelsize": 10, "legend.fontsize": 8.4,
                     "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
L = [json.loads(l) for l in open(f"{RUN}/log.jsonl") if l.strip()]
P = [x for x in L if x.get("curve")]
u = np.array([x["upd"] for x in P]); J = np.array([x["J_dev_fraud"] for x in P]); F = np.array([x["dev_uncal"]["TI-F1"] for x in P])
C = "#1B7837"
fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.4))
axs[0].plot(u, J, color=C, lw=1.8, label="STEP-IN (TIPO)", zorder=3)
axs[1].plot(u, F, color=C, lw=1.8, zorder=3, label="Dev TI-F1 (uncalibrated)")
done = os.path.exists(f"{RUN}/eval.json")
UPE = 9164 // 32                                      # updates per epoch (train calls / batch)
if done:                                              # mark the Dev-selected checkpoint (end of its epoch)
    be = json.load(open(f"{RUN}/eval.json"))["best_epoch"]; ub = be * UPE
    i = int(np.argmin(abs(u - ub)))
    for ax, Y in ((axs[0], J), (axs[1], F)):
        ax.scatter([u[i]], [Y[i]], s=34, color=C, edgecolor="white", lw=1.2, zorder=4, label=f"Dev-selected (epoch {be})")
axs[1].axhline(89.01, color="#6E7781", lw=1.0, ls="--", zorder=2, label="Final test TI-F1 (2%): 89.01")
axs[1].set_ylim(84, 92)
axs[1].legend(frameon=True, facecolor="white", edgecolor="#E5E7EB", framealpha=1, loc="lower right")
for ax in axs:
    ax.grid(color="#D9D9D9", lw=0.6, ls=(0, (4, 3))); ax.set_axisbelow(True); ax.set_xlabel("Optimisation updates")
axs[0].set_ylabel(r"Exact Dev utility $J$ per fraud call ↑"); axs[1].set_ylabel("Dev TI-F1 (%) ↑")
axs[0].set_title("(a) Training curve: utility", fontweight="bold", fontsize=10.5)
axs[1].set_title("(b) Training curve: Dev TI-F1", fontweight="bold", fontsize=10.5)
axs[0].legend(frameon=True, facecolor="white", edgecolor="#E5E7EB", framealpha=1, loc="lower right")
fig.tight_layout(w_pad=1.5)
for ext in ("png", "pdf"): fig.savefig(f"{O}/final_training_curves.{ext}", dpi=300, bbox_inches="tight")
print(f"points {len(u)}  updates 0..{u[-1]}  finished={done}")
print(f"J: start {J[0]:.3f}  end {J[-1]:.3f}  max {J.max():.3f}")
print(f"Dev TI-F1 (uncal): start {F[0]:.2f}  end {F[-1]:.2f}  max {F.max():.2f}  min {F.min():.2f}")
print("saved", f"{O}/final_training_curves.png")
