# Convergence figure, 3 seeds, optimised reward: TIPO vs GRPO (G=8), same Stage-2 init and settings.
#  (a) exact Dev J(theta) vs optimisation updates   (b) exact Dev J vs training time (CPU, curve points not timed)
#  (c) Dev TI-F1 (uncalibrated rule) vs updates
# Lines = mean over seeds, bands = min..max over seeds.
#   python stepin_v5/plot_convergence5b.py --runs runs/stepin_v5_all5/curve_opt --out runs/stepin_v5_all5/figures/convergence_opt
import argparse, glob, json, os
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser(); ap.add_argument("--runs", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--methods", default="tipo,grpo8")
A = ap.parse_args(); os.makedirs(os.path.dirname(A.out), exist_ok=True)
STY = {"tipo": ("TIPO (exact)", "#2E8B3E", "-"), "grpo8": ("GRPO ($G{=}8$)", "#7A7A7A", (0, (4, 2)))}
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9.5, "axes.labelsize": 10, "legend.fontsize": 9,
                     "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
GRID = dict(color="#D9D9D9", lw=0.6, ls=(0, (4, 3)))


def curves(path):
    P = [json.loads(l) for l in open(f"{path}/log.jsonl") if '"curve"' in l]
    return (np.array([p["upd"] for p in P]), np.array([p["train_sec"] / 60 for p in P]),
            np.array([p["J_dev_fraud"] for p in P]), np.array([p["dev_uncal"]["TI-F1"] if "dev_uncal" in p else np.nan for p in P]))


D = {}
for m in A.methods.split(","):
    runs = sorted(p for p in glob.glob(f"{A.runs}/{m}_s*") if os.path.exists(f"{p}/log.jsonl"))
    C = [curves(p) for p in runs]; n = min(len(c[0]) for c in C)
    D[m] = {"n_seeds": len(C), "upd": C[0][0][:n], "min": np.mean([c[1][:n] for c in C], 0),
            "J": np.array([c[2][:n] for c in C]), "F": np.array([c[3][:n] for c in C])}

fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.1))
for m, d in D.items():
    lab, col, ls = STY[m]
    for ax, x, Y in ((axs[0], d["upd"], d["J"]), (axs[1], d["min"], d["J"]), (axs[2], d["upd"], d["F"])):
        ax.plot(x, Y.mean(0), color=col, ls=ls, lw=1.7, label=f"{lab}, {d['n_seeds']} seed{'s' if d['n_seeds'] > 1 else ''} (mean; band = min–max)")
        if len(Y) > 1:
            ax.fill_between(x, Y.min(0), Y.max(0), color=col, alpha=0.18, lw=0)
J0 = D[list(D)[0]]["J"][0, 0]; F0 = D[list(D)[0]]["F"][0, 0]
for ax, y0 in ((axs[0], J0), (axs[1], J0), (axs[2], F0)):
    ax.axhline(y0, color="#9CA3AF", lw=0.7, ls=":"); ax.grid(**GRID); ax.set_axisbelow(True)
axs[0].annotate("Stage-2 init", (0, J0), xytext=(4, 3), textcoords="offset points", color="#59636e", fontsize=7.5)
axs[0].set_xlabel("Optimisation updates"); axs[0].set_ylabel(r"Exact Dev $J(\theta;X)$ per fraud call")
axs[1].set_xlabel("Training time (CPU min, 2 threads)"); axs[1].set_ylabel(r"Exact Dev $J(\theta;X)$")
axs[2].set_xlabel("Optimisation updates"); axs[2].set_ylabel("Dev TI-F1 (%)")
for ax, t in zip(axs, ("(a) Utility vs. updates", "(b) Utility vs. time", "(c) TI-F1 vs. updates")):
    ax.set_title(t, fontweight="bold", fontsize=10)
h, l = axs[0].get_legend_handles_labels()
fig.tight_layout(w_pad=1.2)
fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.08))
for ext in ("png", "pdf"):
    fig.savefig(f"{A.out}.{ext}", dpi=300, bbox_inches="tight")

# caption numbers
S = {}
for m, d in D.items():
    Jm, Fm = d["J"].mean(0), d["F"].mean(0)
    S[m] = {"seeds": d["n_seeds"], "J_init": round(float(Jm[0]), 4), "J_best_mean": round(float(Jm.max()), 4),
            "J_final_mean": round(float(Jm[-1]), 4), "J_final_range": [round(float(d["J"][:, -1].min()), 4), round(float(d["J"][:, -1].max()), 4)],
            "TI-F1_init": round(float(Fm[0]), 2), "TI-F1_best_mean": round(float(np.nanmax(Fm)), 2) if np.isfinite(Fm).any() else None,
            "TI-F1_best_at_upd": int(d["upd"][int(np.nanargmax(Fm))]) if np.isfinite(Fm).any() else None, "TI-F1_final_mean": round(float(Fm[-1]), 2),
            "total_updates": int(d["upd"][-1]), "total_train_min": round(float(d["min"][-1]), 2)}
if len(D) == 2:
    a, b = list(D)
    tgt = min(S[a]["J_best_mean"], S[b]["J_best_mean"])
    for m, d in D.items():
        Jm = d["J"].mean(0); i = int(np.argmax(Jm >= tgt - 1e-9))
        S[m]["to_common_J"] = {"J": round(tgt, 4), "updates": int(d["upd"][i]), "train_min": round(float(d["min"][i]), 2)}
    ftg = min(S[a]["TI-F1_best_mean"] or 0, S[b]["TI-F1_best_mean"] or 0)
    for m, d in (D.items() if ftg else []):
        Fm = d["F"].mean(0); i = int(np.argmax(Fm >= ftg - 1e-9))
        S[m]["to_common_TI-F1"] = {"TI-F1": ftg, "updates": int(d["upd"][i]), "train_min": round(float(d["min"][i]), 2)}
json.dump(S, open(f"{A.out}.json", "w"), indent=1)
print(json.dumps(S, indent=1))
