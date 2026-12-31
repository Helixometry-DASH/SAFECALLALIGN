# Benign vs fraud: how the model's alarm emerges turn by turn. Main all-language model, all 5 languages,
# seen + unseen test pooled (old-split evals = calls held out from that model's training). Signal per turn:
# P(intervene) = 1 - p_none. Mean over calls, 95% bootstrap CI. Turns 0-3 are the prefix shared by each benign/fraud twin.
import json, glob, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = "/home/girish/Girish/SAFECALLALIGN"; OUT = f"{ROOT}/runs/stepin_v4_en/figures"
calls = {}
for d in sorted(glob.glob(f"{ROOT}/runs/eval_ETPA_final_all5_s0_*_test*")):
    for f in ("s0.jsonl", "s1.jsonl"):
        for l in open(f"{d}/{f}"):
            c = json.loads(l); assert c["id"] not in calls; calls[c["id"]] = c
T = min(len(c["decisions"]) for c in calls.values())
assert all([x["turn"] for x in c["decisions"][:T]] == list(range(T)) for c in calls.values())
P = {v: np.array([[1 - x["p_none"] for x in c["decisions"][:T]] for c in calls.values() if c["variant"] == v]) for v in ("fraud", "benign")}
rng = np.random.default_rng(0)
def ci(M):
    B = np.stack([M[rng.integers(0, len(M), len(M))].mean(0) for _ in range(2000)])
    return M.mean(0) * 100, np.percentile(B, 2.5, 0) * 100, np.percentile(B, 97.5, 0) * 100

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.labelsize": 12, "xtick.labelsize": 10.5,
                     "ytick.labelsize": 10.5, "legend.fontsize": 10.5, "pdf.fonttype": 42})
FR, BN, INK, MUTED, GRID = "#B4462B", "#2E6FBA", "#1F2328", "#6B7280", "#E5E7EB"
x = np.arange(T)
fig, ax = plt.subplots(figsize=(6.4, 3.9))
ax.axvspan(-0.5, 3.5, color="#F1F3F5", lw=0, zorder=0)
ax.text(1.5, 104, "Shared opening", ha="center", va="bottom", fontsize=10, color=MUTED)
ax.axvline(3.5, color="#9CA3AF", lw=0.9, ls=(0, (3, 2)), zorder=1)
ax.text(3.65, 104, "Calls diverge", ha="left", va="bottom", fontsize=10, color=MUTED)
res = {}
for v, col, lab, mk in (("fraud", FR, "Fraud calls", "o"), ("benign", BN, "Benign calls", "s")):
    m, lo, hi = ci(P[v]); res[v] = (m, lo, hi)
    ax.fill_between(x, lo, hi, color=col, alpha=0.18, lw=0, zorder=2)
    ax.plot(x, m, color=col, lw=2.4, marker=mk, ms=5.5, markeredgecolor="white", markeredgewidth=0.9,
            label=f"{lab} (n = {len(P[v]):,})", zorder=3)
mF, mB = res["fraud"][0], res["benign"][0]
k = T - 1
ax.annotate("", xy=(k + 0.35, mF[k]), xytext=(k + 0.35, mB[k]),
            arrowprops=dict(arrowstyle="<->", color=INK, lw=1.0, shrinkA=2, shrinkB=2))
ax.text(k + 0.5, (mF[k] + mB[k]) / 2, f"{mF[k] - mB[k]:.0f}-point\ngap", ha="left", va="center", fontsize=10, color=INK)
ax.set_xlim(-0.5, T - 1 + 2.9); ax.set_ylim(-3, 112); ax.set_yticks(range(0, 101, 20))
ax.set_xticks(range(0, T, 1)); ax.set_xlabel("Turn in call"); ax.set_ylabel("Mean probability of intervening (%)")
ax.grid(axis="y", color=GRID, lw=0.7); ax.set_axisbelow(True)
for sp in ax.spines.values(): sp.set_visible(True); sp.set_color("#374151"); sp.set_linewidth(0.9)
ax.legend(frameon=True, facecolor="white", edgecolor="#E5E7EB", framealpha=1, loc="center right", bbox_to_anchor=(0.80, 0.42))
fig.tight_layout()
for ext in ("png", "pdf"): fig.savefig(f"{OUT}/fraud_emergence_benign_vs_fraud.{ext}", dpi=300, bbox_inches="tight")
json.dump({"source": "eval_ETPA_final_all5_s0_{en,hi,hi_en,ko,zh}_{test,test_unseen}", "signal": "1 - p_none", "turns": T,
           "n": {v: len(P[v]) for v in P}, **{f"{v}_{s}": [round(float(u), 2) for u in res[v][i]] for v in res for i, s in enumerate(("mean", "lo95", "hi95"))}},
          open(f"{OUT}/fraud_emergence_benign_vs_fraud.json", "w"), indent=1)
print(T, {v: len(P[v]) for v in P}); print("fraud ", np.round(mF, 1)); print("benign", np.round(mB, 1))
