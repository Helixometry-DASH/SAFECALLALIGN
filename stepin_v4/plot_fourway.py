# (a) TIR vs BCFAR and (b) NID vs BCFAR for 4 methods, operating points eps = 1, 2, 5, 10, 15 %
# (conformal tau(s0) on the 100 calibration calls). One figure per test split.
import json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
O = "/home/girish/Girish/SAFECALLALIGN/runs/stepin_v4_en"
M = [("TIPO", "tipo", "#2E8B3E", "o", "-"),
     ("Sampled TIPO", "stipo", "#2563EB", "s", (0, (5, 2))),
     ("C-GRPO", "cgrpo_gr", "#F08A24", "^", (0, (6, 2, 1.5, 2))),
     ("GRPO", "grpo", "#7A7A7A", "D", (0, (1.2, 1.6)))]
SEEDS = (0, 1, 2)   # same init (tdpo_m1_lr1e-4) and hyper-parameters; points = mean over seeds
EPS = (1, 2, 5, 10, 15)
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 10, "axes.labelsize": 10.5, "xtick.labelsize": 9.5,
                     "ytick.labelsize": 9.5, "legend.fontsize": 9, "pdf.fonttype": 42})
out = {}
for split in ("test", "test_unseen"):
    fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.3))
    for ax, key, title, ylab in ((axs[0], "TIR", "(a) Intervention Recall", "TIR (%) ↑"),
                                 (axs[1], "NID", "(b) Intervention Delay", "NID (%) ↓")):
        for name, run, col, mk, ls in M:
            PS = [{p["eps_pct"]: p[split] for p in json.load(open(f"{O}/fourway/{run}_s{s}/tradeoff.json"))["points"]} for s in SEEDS]
            x = [sum(P[e]["BCFAR"] for P in PS) / len(PS) for e in EPS]; y = [sum(P[e][key] for P in PS) / len(PS) for e in EPS]
            out.setdefault(split, {}).setdefault(name, {})[key] = list(zip(EPS, x, y))
            ax.plot(x, y, color=col, ls=ls, lw=1.8, marker=mk, ms=5.5, markeredgecolor="white", markeredgewidth=0.7,
                    label=name, zorder=3 if run == "tipo" else 2)
        ax.set_title(title, fontweight="bold", fontsize=11); ax.set_xlabel("BCFAR (%)"); ax.set_ylabel(ylab)
        ax.grid(color="#D9D9D9", lw=0.6, ls=(0, (4, 3))); ax.set_axisbelow(True); ax.set_xlim(left=0)
    axs[0].legend(frameon=True, facecolor="white", edgecolor="#E5E7EB", framealpha=1, loc="lower right")
    fig.tight_layout(w_pad=2.5)
    name = "fourway_tradeoff_seen" if split == "test" else "fourway_tradeoff_unseen"
    for ext in ("png", "pdf"): fig.savefig(f"{O}/figures/{name}.{ext}", dpi=300, bbox_inches="tight")
json.dump(out, open(f"{O}/figures/fourway_tradeoff.json", "w"), indent=1)
print("saved")
