# Fair comparison under the SAME event reward: (a) GRPO final TI-F1 vs group size G, TIPO as reference band;
# (b) training time vs G; (c) TI-F1 vs fraction of training pairs, TIPO vs GRPO (G=8). Seen test, uncalibrated rule.
import json, os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
O = "/home/girish/Girish/SAFECALLALIGN/runs/stepin_v5_all5"; OUT = f"{O}/figures"
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9.5, "axes.labelsize": 10, "legend.fontsize": 8.5,
                     "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
GRID = dict(color="#D9D9D9", lw=0.6, ls=(0, (4, 3))); TC, GC = "#2E8B3E", "#7A7A7A"
def v(p, k="TI-F1", sp="test_uncalibrated"):
    x = json.load(open(f"{p}/eval.json"))[sp][k]; return x["v"] if isinstance(x, dict) else x
def tmin(p):
    return sum(json.loads(l).get("train_sec", 0) for l in open(f"{p}/log.jsonl") if '"epoch"' in l) / 60
TIPO = [f"{O}/tipo_round2/rep1.5_cben1"] + [f"{O}/tipo_round2/rep1.5_cben1_s{s}" for s in (1, 2)]
Gs = [2, 4, 8, 16, 32]; GP = [f"{O}/fair/grpo_G{g}" for g in Gs]
tf = np.array([v(p) for p in TIPO]); tt = np.mean([tmin(p) for p in TIPO])
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.0))
ax = axs[0]
ax.axhspan(tf.min(), tf.max(), color=TC, alpha=0.15, lw=0); ax.axhline(tf.mean(), color=TC, lw=1.8, label="TIPO (3 seeds)")
ax.plot(Gs, [v(p) for p in GP], color=GC, ls=(0, (4, 2)), marker="D", ms=5, markeredgecolor="white", lw=1.6, label="GRPO (1 seed)")
ax.set_xscale("log", base=2); ax.set_xticks(Gs); ax.set_xticklabels(Gs); ax.minorticks_off()
ax.set_xlabel("GRPO group size $G$"); ax.set_ylabel("Seen TI-F1 (%)"); ax.set_title("(a) Final TI-F1", fontweight="bold", fontsize=10)
ax = axs[1]
ax.axhline(tt, color=TC, lw=1.8, label="TIPO"); ax.plot(Gs, [tmin(p) for p in GP], color=GC, ls=(0, (4, 2)), marker="D", ms=5, markeredgecolor="white", lw=1.6, label="GRPO")
ax.set_xscale("log", base=2); ax.set_xticks(Gs); ax.set_xticklabels(Gs); ax.minorticks_off(); ax.set_ylim(0, tt * 1.15)
ax.set_xlabel("GRPO group size $G$"); ax.set_ylabel("Training time, 15 epochs (CPU min)"); ax.set_title("(b) Training cost", fontweight="bold", fontsize=10)
ax = axs[2]; fr = [0.1, 0.25, 0.5, 1.0]
ty = [v(f"{O}/fair/tipo_f{f}") for f in fr[:-1]] + [tf.mean()]; gy = [v(f"{O}/fair/grpo8_f{f}") for f in fr[:-1]] + [v(f"{O}/fair/grpo_G8")]
ax.plot([100 * f for f in fr], ty, color=TC, marker="o", ms=5, markeredgecolor="white", lw=1.8, label="TIPO")
ax.plot([100 * f for f in fr], gy, color=GC, ls=(0, (4, 2)), marker="D", ms=5, markeredgecolor="white", lw=1.6, label="GRPO ($G{=}8$)")
ax.set_xscale("log"); ax.set_xticks([10, 25, 50, 100]); ax.set_xticklabels(["10", "25", "50", "100"]); ax.minorticks_off()
ax.set_xlabel("Training calls used for RL (%)"); ax.set_ylabel("Seen TI-F1 (%)"); ax.set_title("(c) Less RL data", fontweight="bold", fontsize=10)
for a in axs: a.grid(**GRID); a.set_axisbelow(True)
axs[0].legend(frameon=False, loc="lower right"); axs[2].legend(frameon=False, loc="lower right")
fig.tight_layout()
for e in ("png", "pdf"): fig.savefig(f"{OUT}/fig_fair_same_reward.{e}", dpi=300, bbox_inches="tight")
N = {"tipo_3seed": [round(tf.mean(), 2), round(tf.min(), 2), round(tf.max(), 2)], "tipo_min": round(tt, 1),
     "grpo_by_G": {g: [round(v(p), 2), round(tmin(p), 1)] for g, p in zip(Gs, GP)}, "frac": {"tipo": dict(zip(fr, np.round(ty, 2).tolist())), "grpo": dict(zip(fr, np.round(gy, 2).tolist()))}}
json.dump(N, open(f"{OUT}/fair_numbers.json", "w"), indent=1); print(json.dumps(N))
