# Model belief per turn (Stage 1 P(fraud)), fraud calls whose first fraud evidence comes late vs their benign twins.
# English seen + unseen test pooled. Solid: first evidence at turn >= 6; dashed: >= 8. Mean, 95% bootstrap CI.
import json, sys, numpy as np, torch, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = "/home/girish/Girish/SAFECALLALIGN"; sys.path.insert(0, f"{ROOT}/stepin_v4"); sys.path.insert(0, f"{ROOT}/scripts")
from common4 import load_split
O = f"{ROOT}/runs/stepin_v4_en"; FEAT = f"{O}/feat_C"; T = 15
def fe(c):
    t = [x["turn"] for e in c["events"] for x in (e.get("evidence") or []) if isinstance(x.get("turn"), int)]; return min(t) if t else None
spl = {c["id"]: s for s in ("test", "test_unseen") for c in load_split(s)}
calls = {c["id"]: c for s in ("test", "test_unseen") for c in load_split(s)}
assert all(c["divergence_turn"] == 4 and c["n_turns"] >= T for c in calls.values())
pf = lambda i: torch.load(f"{FEAT}/{spl[i]}/{i}.pt")["p"]["F"][:T, 1].float().numpy()
rng = np.random.default_rng(0)
def ci(M):
    B = np.stack([M[rng.integers(0, len(M), len(M))].mean(0) for _ in range(2000)])
    return M.mean(0) * 100, np.percentile(B, 2.5, 0) * 100, np.percentile(B, 97.5, 0) * 100
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.labelsize": 12, "xtick.labelsize": 10.5,
                     "ytick.labelsize": 10.5, "legend.fontsize": 10, "pdf.fonttype": 42})
FR, BN, MUTED, GRID = "#B4462B", "#2E6FBA", "#6B7280", "#E5E7EB"
x = np.arange(T); fig, ax = plt.subplots(figsize=(6.6, 4.0))
ax.axvspan(-0.5, 3.5, color="#F1F3F5", lw=0, zorder=0)
ax.text(1.5, 97, "shared\nprefix", ha="center", va="top", fontsize=10, color=MUTED)
res = {}
SHOW = {("fraud", 8), ("benign", 6)}
for k, ls in ((6, "-"), (8, (0, (4, 2)))):
    ids = [i for i, c in calls.items() if c["variant"] == "fraud" and fe(c) is not None and fe(c) >= k]
    for v, col in (("fraud", FR), ("benign", BN)):
        M = np.array([pf(i if v == "fraud" else i.replace("__fraud", "__benign")) for i in ids])
        m, lo, hi = ci(M); res[f"{v}_fe{k}"] = {"n": len(ids), "mean": [round(float(u), 1) for u in m]}
        if (v, k) not in SHOW: continue      # shown: fraud with first cue at turn 8+, benign twins of the turn-6+ set
        ax.fill_between(x, lo, hi, color=col, alpha=0.13, lw=0, zorder=2)
        ax.plot(x, m, color=col, lw=2.3, ls="-", zorder=3,
                label=f"{v.title()}, first fraud cue at turn {k}+ (n = {len(ids)})")
    ax.axvline(k, color="#9CA3AF", lw=0.8, ls=":", zorder=1)
ax.set_xlim(-0.3, T - 1 + 0.3); ax.set_ylim(0, 100); ax.set_xticks(range(0, T, 2))
ax.set_xlabel(""); ax.set_ylabel(""); ax.set_axisbelow(True)
for sp in ax.spines.values(): sp.set_visible(True); sp.set_color("#374151"); sp.set_linewidth(0.9)
from matplotlib.lines import Line2D
N = {k: res[f"fraud_fe{k}"]["n"] for k in (6, 8)}
H = [Line2D([], [], color=FR, lw=2.6), Line2D([], [], color=BN, lw=2.6)]
L = ["Fraud", "Benign"]
ax.legend(H, L, frameon=True, facecolor="white", edgecolor="#E5E7EB", framealpha=1, loc="lower right",
          bbox_to_anchor=(0.99, 0.14), handlelength=2.4, borderpad=0.6, fontsize=9.5, labelspacing=0.35)
fig.tight_layout()
for ext in ("png", "pdf"): fig.savefig(f"{O}/figures/fraud_emergence_late_cue.{ext}", dpi=300, bbox_inches="tight")
json.dump(res, open(f"{O}/figures/fraud_emergence_late_cue.json", "w"), indent=1)
for k, r in res.items(): print(k, r["n"], [int(round(u)) for u in r["mean"]])
