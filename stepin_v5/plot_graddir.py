# Gradient direction vs group size G: cosine of sampled gradients to the exact TIPO gradient.
# Three methods only: TIPO (exact), Sampled TIPO, GRPO. Same style as stepin_v4/plot_gradvar_left.py.
#   python stepin_v5/plot_graddir.py <gradvar_dir> <out_stem>
import json, glob, sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
D, OUT = sys.argv[1], sys.argv[2]
R = [r for f in glob.glob(f"{D}/*_mu0.json") for r in json.load(open(f))["rows"] if r["mu"] == 0.0]
get = lambda m, k: [(r["G"], r[k]) for r in sorted(R, key=lambda r: r["G"]) if r["method"] == m]
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 10, "axes.labelsize": 10.5, "legend.fontsize": 9, "pdf.fonttype": 42})
S = [("Sampled TIPO", "stipo", "#2563EB", "s", (0, (5, 2))), ("GRPO", "grpo", "#7A7A7A", "D", (0, (1.2, 1.6)))]
fig, ax = plt.subplots(figsize=(4.8, 3.4))
for n, m, c, mk, ls in S:
    G, y = zip(*get(m, "cos_exact"))
    ax.plot(G, y, color=c, ls=ls, lw=1.8, marker=mk, ms=5.5, markeredgecolor="white", label=n, zorder=3)
    print(n, dict(zip(G, [round(v, 3) for v in y])))
ax.axhline(1.0, color="#2E8B3E", lw=2.0, label="TIPO", zorder=4)
ax.set_xscale("log", base=2); ax.set_xticks([2, 4, 8, 16, 32, 64]); ax.set_xticklabels([2, 4, 8, 16, 32, 64]); ax.minorticks_off()
ax.set_ylim(min(0.35, min(r["cos_exact"] for r in R) - 0.05), 1.03)
# no axis labels or title (requested: numbers only)
ax.grid(color="#D9D9D9", lw=0.6, ls=(0, (4, 3))); ax.set_axisbelow(True)
ax.legend(frameon=True, facecolor="white", edgecolor="#E5E7EB", framealpha=1, loc="lower right")
fig.tight_layout()
for ext in ("png", "pdf"): fig.savefig(f"{OUT}.{ext}", dpi=300, bbox_inches="tight")
print("saved", OUT)
