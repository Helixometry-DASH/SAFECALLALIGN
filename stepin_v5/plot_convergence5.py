# Convergence figure: exact expected protective utility J(theta) on held-out Dev fraud calls
# (lattice, no sampling, training reward) vs optimisation updates and vs training time. TIPO vs GRPO G=8,
# same init (Stage-2 policy), same beta / c_u / xi / lr / batch. Curve points are not counted in the time axis.
#   python stepin_v5/plot_convergence5.py --runs runs/stepin_v5_all5/curve --out paper_figs/convergence_v5
import argparse, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--runs", required=True); ap.add_argument("--out", required=True)
A = ap.parse_args()
os.makedirs(os.path.dirname(A.out) or ".", exist_ok=True)

RUNS = [("tipo", "TIPO (exact)", "#0072B2", "-"), ("grpo8", "GRPO ($G{=}8$)", "#D55E00", "--")]
INK, MUTED, GRID = "#1f2328", "#59636e", "#d8dee4"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.6, "pdf.fonttype": 42})


def read(name):
    P, best = [], None
    for l in open(os.path.join(A.runs, name, "log.jsonl")):
        d = json.loads(l)
        if d.get("curve"):
            P.append(d)
        if "best_epoch" in d:
            best = d["best_epoch"]
    return P, best


data = {k: read(k) for k, *_ in RUNS}
fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.3), sharey=True)
for ax, xkey, xlab, scale in ((axs[0], "upd", "Optimisation updates", 1.0),
                              (axs[1], "train_sec", "Training time (CPU min, 2 threads)", 1 / 60)):
    for k, lab, col, ls in RUNS:
        P, _ = data[k]
        ax.plot([p[xkey] * scale for p in P], [p["J_dev_fraud"] for p in P], color=col, ls=ls, lw=1.6, label=lab)
    ax.set_xlabel(xlab)
    ax.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axs[0].set_ylabel(r"Exact Dev $J(\theta;X)$ per fraud call")
J0 = data["tipo"][0][0]["J_dev_fraud"]
for ax in axs:
    ax.axhline(J0, color=MUTED, lw=0.6, ls=":")
axs[0].annotate("Stage-2 init", (0, J0), xytext=(4, 3), textcoords="offset points", color=MUTED, fontsize=7)
axs[0].legend(frameon=False, loc="lower right")
fig.tight_layout(w_pad=1.0)
fig.savefig(A.out + ".pdf"); fig.savefig(A.out + ".png", dpi=300)

# numbers for the caption / text
summ = {}
for k, lab, *_ in RUNS:
    P, best = data[k]; Jmax = max(p["J_dev_fraud"] for p in P); J0 = P[0]["J_dev_fraud"]
    tgt = J0 + 0.9 * (Jmax - J0)
    hit = next(p for p in P if p["J_dev_fraud"] >= tgt)
    summ[k] = {"J_init": J0, "J_max": Jmax, "J_final": P[-1]["J_dev_fraud"], "best_dev_epoch": best,
               "updates_to_90pct": hit["upd"], "train_min_to_90pct": round(hit["train_sec"] / 60, 2),
               "total_updates": P[-1]["upd"], "total_train_min": round(P[-1]["train_sec"] / 60, 2),
               "P_alarm_dev_benign_final": P[-1]["P_alarm_dev_benign"]}
for k in summ:   # common target: best J reached by the weaker method
    pass
Jc = min(s["J_max"] for s in summ.values())
for k, *_ in RUNS:
    P, _ = data[k]; hit = next((p for p in P if p["J_dev_fraud"] >= Jc - 1e-9), None)
    summ[k]["to_common_Jmax"] = {"J": Jc, "updates": hit["upd"], "train_min": round(hit["train_sec"] / 60, 2)} if hit else None
json.dump(summ, open(A.out + ".json", "w"), indent=1)
print(json.dumps(summ, indent=1))
