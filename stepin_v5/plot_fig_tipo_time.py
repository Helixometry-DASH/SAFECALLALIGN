# Utility J (exact, Dev fraud) vs wall-clock training time, TIPO vs sampled TIPO G=8 / G=128.
# Time = train_sec logged at each curve point (training only; Dev evaluation excluded). 3 seeds, mean + min-max band.
import glob, json, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

R = "/home/girish/Girish/SAFECALLALIGN/runs/stepin_v5_all5"; O = f"{R}/fig_tipo"
M = [("TIPO", f"{R}/curve_opt/tipo_s*", "#1B7837", "-"),
     ("Sampled TIPO (G=8)", f"{O}/stipo8_s*", "#2166AC", (0, (5, 2))),
     ("Sampled TIPO (G=128)", f"{O}/stipo128_s*", "#00BFC4", (0, (2.5, 1.5)))]
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9.5, "axes.labelsize": 10, "legend.fontsize": 8.4,
                     "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(4.8, 3.4))
for lab, pat, c, ls in M:
    runs = sorted(p for p in glob.glob(pat) if os.path.exists(f"{p}/eval.json"))
    C = [[json.loads(l) for l in open(f"{p}/log.jsonl") if '"curve"' in l] for p in runs]
    n = min(len(x) for x in C)
    T = np.array([[r["train_sec"] / 60 for r in x[:n]] for x in C]); J = np.array([[r["J_dev_fraud"] for r in x[:n]] for x in C])
    t = T.mean(0)
    ax.plot(t, J.mean(0), color=c, ls=ls, lw=1.8, label=lab, zorder=3)
    ax.fill_between(t, J.min(0), J.max(0), color=c, alpha=0.15, lw=0)
    print(f"{lab:24s} seeds {len(C)}  total {t[-1]:5.1f} min  final J {J[:, -1].mean():.3f}  "
          f"time to J>=3.80: {t[np.argmax(J.mean(0) >= 3.80)] if (J.mean(0) >= 3.80).any() else float('nan'):.1f} min")
ax.set_xlabel("Training time (min, CPU)"); ax.set_ylabel("Exact Dev utility $J$ per fraud call ↑")
ax.grid(True, ls="--", alpha=0.45); ax.set_axisbelow(True)
ax.legend(frameon=True, facecolor="white", edgecolor="#E5E7EB", framealpha=1, loc="lower right")
fig.tight_layout()
for e in ("png", "pdf"):
    fig.savefig(f"{O}/panel_time_utility.{e}", dpi=300, bbox_inches="tight")
print("saved", f"{O}/panel_time_utility.png")
