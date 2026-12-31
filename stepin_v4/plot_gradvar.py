# Gradient quality vs group size G at the shared init (tdpo_m1_lr1e-4), 8 batches x 32 calls, 32 repeats, mu = 0.
import json, glob, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
D = "/home/girish/Girish/SAFECALLALIGN/runs/stepin_v4_en/gradvar"; O = "/home/girish/Girish/SAFECALLALIGN/runs/stepin_v4_en/figures"
R = [r for f in glob.glob(f"{D}/*_mu0.json") for r in json.load(open(f))["rows"] if r["mu"] == 0.0]
get = lambda m, k: [(r["G"], r[k]) for r in sorted(R, key=lambda r: r["G"]) if r["method"] == m]
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 10, "axes.labelsize": 10.5, "legend.fontsize": 9, "pdf.fonttype": 42})
S = [("Sampled TIPO", "stipo", "#2563EB", "s", (0, (5, 2))), ("C-GRPO", "cgrpo_gr", "#F08A24", "^", (0, (6, 2, 1.5, 2))),
     ("GRPO", "grpo", "#7A7A7A", "D", (0, (1.2, 1.6)))]
fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.3))
ax = axs[0]
for n, m, c, mk, ls in S:
    G, y = zip(*get(m, "cos_exact")); ax.plot(G, y, color=c, ls=ls, lw=1.8, marker=mk, ms=5.5, markeredgecolor="white", label=n, zorder=3 if m == "stipo" else 2)
ax.axhline(1.0, color="#2E8B3E", lw=2.0, label="TIPO (exact)", zorder=4)
ax.set_xscale("log", base=2); ax.set_xticks([2, 4, 8, 16, 32, 64]); ax.set_xticklabels([2, 4, 8, 16, 32, 64])
ax.set_ylim(0.35, 1.03); ax.set_xlabel("Group size G"); ax.set_ylabel("Cosine to exact gradient ↑")
ax.set_title("(a) Gradient direction", fontweight="bold", fontsize=11)
ax = axs[1]
G, y = zip(*get("stipo", "rel_err")); ax.plot(G, y, color="#2563EB", ls=(0, (5, 2)), lw=1.8, marker="s", ms=5.5, markeredgecolor="white", label="Sampled TIPO: error vs exact")
for n, m, c, mk, ls in S[1:]:
    G, y = zip(*get(m, "rel_var")); ax.plot(G, y, color=c, ls=ls, lw=1.8, marker=mk, ms=5.5, markeredgecolor="white", label=f"{n}: sampling variance")
g = np.array([2, 64]); ax.plot(g, 0.36 * 8 / g, color="#9CA3AF", lw=0.9, ls=":", label="∝ 1/G")
ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xticks([2, 4, 8, 16, 32, 64]); ax.set_xticklabels([2, 4, 8, 16, 32, 64])
ax.set_xlabel("Group size G"); ax.set_ylabel("Relative squared error ↓")
ax.set_title("(b) Gradient noise (TIPO = 0)", fontweight="bold", fontsize=11)
for a in axs:
    a.grid(color="#D9D9D9", lw=0.6, ls=(0, (4, 3))); a.set_axisbelow(True)
    a.axvline(8, color="#9CA3AF", lw=0.8, ls=(0, (2, 2)))
axs[0].legend(frameon=True, facecolor="white", edgecolor="#E5E7EB", framealpha=1, loc="lower right")
axs[1].legend(frameon=True, facecolor="white", edgecolor="#E5E7EB", framealpha=1, loc="lower left", fontsize=8.2)
fig.tight_layout(w_pad=2.5)
for ext in ("png", "pdf"): fig.savefig(f"{O}/gradient_error_vs_G.{ext}", dpi=300, bbox_inches="tight")
print("saved")
