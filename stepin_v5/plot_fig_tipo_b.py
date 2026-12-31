# Panel (b): training curves, same Stage-2 init and settings (optimised reward c_u 1.0, c_rep 1.5, c_ben 1.0 for the
# TIPO family), 3 seeds, a curve point every 30 updates. Lines = mean over finished seeds, bands = min..max.
#   TIPO, GRPO G=8          : runs/stepin_v5_all5/curve_opt/{tipo,grpo8}_s*
#   Sampled TIPO G=8, G=128 : runs/stepin_v5_all5/fig_tipo/{stipo8,stipo128}_s*
# Left: exact Dev utility J (what every method optimises); right: Dev TI-F1 (uncalibrated rule).
import glob, json, os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = "/home/girish/Girish/SAFECALLALIGN/runs/stepin_v5_all5"; O = f"{R}/fig_tipo"
import sys
ALL = {  # key: (label, run pattern, colour, linestyle); every finished run is kept, choose rows with --rows
    "tipo": ("TIPO", f"{R}/curve_opt/tipo_s*", "#2E8B3E", "-"),
    "stipo8": ("Sampled TIPO (G=8)", f"{O}/stipo8_s*", "#2563EB", (0, (5, 2))),
    "stipo32": ("Sampled TIPO (G=32)", f"{O}/stipo32_s*", "#3B82F6", (0, (3, 1.5))),
    "stipo128": ("Sampled TIPO (G=128)", f"{O}/stipo128_s*", "#0EA5E9", (0, (2, 1.2))),
    "grpo8": ("GRPO (G=8)", f"{R}/curve_opt/grpo8_s*", "#6B7280", (0, (1.2, 1.6))),
    "grpo32": ("GRPO (G=32)", f"{O}/grpo32_s*", "#4B5563", (0, (1.2, 1.6))),
    "grpo128": ("GRPO (G=128)", f"{O}/grpo128_s*", "#374151", (0, (1.2, 1.6))),
    **{f"cgrpo{g}": (f"C-GRPO (G={g})", f"{O}/cgrpo{g}_s*", "#7C3AED", (0, (4, 1.5, 1, 1.5))) for g in (8, 32, 128)},
    **{f"drgrpo{g}": (f"Dr. GRPO (G={g})", f"{O}/drgrpo{g}_s*", "#D97706", (0, (6, 2))) for g in (8, 32, 128)}}
if "--final" in sys.argv:     # final STEP-IN setting (e2e5 features + init): runs in e2e5_curve/, tipo_s0 -> final_s0
    O = f"{R}/e2e5_curve"
    ALL = {k: (lab, f"{O}/{k}_s*", c, ls) for k, (lab, pat, c, ls) in ALL.items()}
rows = (sys.argv[sys.argv.index("--rows") + 1] if "--rows" in sys.argv else "tipo,stipo8,stipo128,grpo8").split(",")
tag = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else ""
right = (sys.argv[sys.argv.index("--rows-right") + 1] if "--rows-right" in sys.argv else "tipo,stipo128,grpo8").split(",")  # Dev TI-F1 subplot
UNIQUE = {"tipo": "#1B7837", "stipo8": "#2166AC", "stipo32": "#67A9CF", "stipo128": "#00BFC4", "grpo8": "#4D4D4D",
          "grpo32": "#878787", "grpo128": "#8C510A", "cgrpo8": "#762A83", "cgrpo32": "#C2A5CF", "cgrpo128": "#E7298A",
          "drgrpo8": "#E66101", "drgrpo32": "#FDB863", "drgrpo128": "#B2182B"}   # --unique: one colour per line
M = [(k,) + ALL[k] for k in rows]
if "--unique" in sys.argv:
    M = [(k, lab, pat, UNIQUE[k], ls) for k, lab, pat, c, ls in M]
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9.5, "axes.labelsize": 10, "legend.fontsize": 8.4,
                     "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})


def curve(p):
    P = [json.loads(l) for l in open(f"{p}/log.jsonl") if '"curve"' in l]
    return np.array([x["upd"] for x in P]), np.array([x["J_dev_fraud"] for x in P]), np.array([x["dev_uncal"]["TI-F1"] for x in P])


fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.4)); summary = []
for key, lab, pat, c, ls in M:
    runs = sorted(p for p in glob.glob(pat) if os.path.exists(f"{p}/eval.json"))      # finished seeds only
    if not runs:
        continue
    C = [curve(p) for p in runs]; n = min(len(x[0]) for x in C); u = C[0][0][:n]
    for ax, k in ((axs[0], 1), (axs[1], 2)):
        if k == 2 and key not in right:
            continue
        Y = np.array([x[k][:n] for x in C])
        ax.plot(u, Y.mean(0), color=c, ls=ls, lw=1.8, label=lab, zorder=3)
        if len(C) > 1:
            ax.fill_between(u, Y.min(0), Y.max(0), color=c, alpha=0.15, lw=0)
    J = np.array([x[1][:n] for x in C]); F = np.array([x[2][:n] for x in C])
    summary.append((lab, len(C), J[:, -1].mean(), J[:, -1].std(), F.max(1).mean(), F[:, -1].mean(), F[:, -1].std()))
for ax in axs:
    ax.grid(color="#D9D9D9", lw=0.6, ls=(0, (4, 3))); ax.set_axisbelow(True); ax.set_xlabel("Optimisation updates")
axs[0].set_ylabel(r"Exact Dev utility $J$ per fraud call ↑"); axs[1].set_ylabel("Dev TI-F1 (%) ↑")
ab = "--ab" in sys.argv                                   # --ab: label the two subplots (a) and (b)
axs[0].set_title("(a) Training curves: utility" if ab else "(b) Training curves: utility", fontweight="bold", fontsize=10.5)
axs[1].set_title("(b) Training curves: Dev TI-F1" if ab else "Training curves: Dev TI-F1", fontweight="bold", fontsize=10.5)
axs[0].legend(frameon=True, facecolor="white", edgecolor="#E5E7EB", framealpha=1, loc="lower right",
              ncol=2 if len(M) > 5 else 1, fontsize=7.2 if len(M) > 5 else 8.4)
fig.tight_layout(w_pad=1.5)
for ext in ("png", "pdf"): fig.savefig(f"{O}/panel_b_training_curves{tag}.{ext}", dpi=300, bbox_inches="tight")
print(f"{'method':24s} seeds  final J (sd)      best Dev TI-F1  final Dev TI-F1 (sd)")
for lab, n, j, js, fb, f, fs in summary:
    print(f"{lab:24s} {n:5d}  {j:6.3f} ({js:.3f})   {fb:6.2f}          {f:6.2f} ({fs:.2f})")
print("saved", f"{O}/panel_b_training_curves{tag}.png")
