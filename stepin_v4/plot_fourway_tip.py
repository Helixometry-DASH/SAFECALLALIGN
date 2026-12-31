# (a) TIP vs BCFAR and (b) TI-F1 vs BCFAR, same-start runs (runs/stepin_v4_en/fourway), mean over seeds, eps = 1,2,5,10,15 %.
import json, os, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
O = "/home/girish/Girish/SAFECALLALIGN/runs/stepin_v4_en"
M = [("TIPO", "tipo", "#2E8B3E", "o", "-"), ("Sampled TIPO", "stipo", "#2563EB", "s", (0, (5, 2))),
     ("C-GRPO", "cgrpo_gr", "#F08A24", "^", (0, (6, 2, 1.5, 2))), ("Dr.GRPO", "drgrpo", "#B4462B", "v", (0, (3, 1.5))),
     ("GRPO", "grpo", "#7A7A7A", "D", (0, (1.2, 1.6)))]
EPS, SEEDS = (1, 2, 5, 10, 15), (0, 1, 2)
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 10, "axes.labelsize": 10.5, "xtick.labelsize": 9.5,
                     "ytick.labelsize": 9.5, "legend.fontsize": 9, "pdf.fonttype": 42})
out = {}
for split, tag in (("test", "seen"), ("test_unseen", "unseen")):
    fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.3))
    for ax, key, title, ylab in ((axs[0], "TIP", "(a) Intervention Precision", "TIP (%) ↑"),
                                 (axs[1], "TI-F1", "(b) Timely Intervention F1", "TI-F1 (%) ↑")):
        for name, run, col, mk, ls in M:
            fs = [f"{O}/fourway/{run}_s{s}/tradeoff.json" for s in SEEDS]
            if not all(os.path.exists(f) for f in fs): continue
            PS = [{p["eps_pct"]: p[split] for p in json.load(open(f))["points"]} for f in fs]
            x = [sum(P[e]["BCFAR"] for P in PS) / 3 for e in EPS]; y = [sum(P[e][key] for P in PS) / 3 for e in EPS]
            out.setdefault(tag, {}).setdefault(name, {})[key] = [list(t) for t in zip(EPS, x, y)]
            ax.plot(x, y, color=col, ls=ls, lw=1.8, marker=mk, ms=5.5, markeredgecolor="white", markeredgewidth=0.7,
                    label=name, zorder=3 if run == "tipo" else 2)
        ax.set_title(title, fontweight="bold", fontsize=11); ax.set_xlabel("BCFAR (%)"); ax.set_ylabel(ylab)
        ax.grid(color="#D9D9D9", lw=0.6, ls=(0, (4, 3))); ax.set_axisbelow(True); ax.set_xlim(left=0)
    axs[1].legend(frameon=True, facecolor="white", edgecolor="#E5E7EB", framealpha=1, loc="lower right")
    fig.tight_layout(w_pad=2.5)
    for ext in ("png", "pdf"): fig.savefig(f"{O}/figures/tradeoff_tip_tif1_{tag}.{ext}", dpi=300, bbox_inches="tight")
json.dump(out, open(f"{O}/figures/tradeoff_tip_tif1.json", "w"), indent=1)
for tag in out:
    print(tag)
    for n, r in out[tag].items(): print(f"  {n:13s} TIP", [round(y, 1) for _, _, y in r["TIP"]], " TI-F1", [round(y, 1) for _, _, y in r["TI-F1"]], " BCFAR", [round(x, 1) for _, x, _ in r["TIP"]])
