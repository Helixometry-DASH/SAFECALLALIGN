# System-level figures for STEP-IN v5 (all five languages). Read from finished runs only.
#   fig_reward_design   old vs new (event) reward, for GRPO and for TIPO: TIP, TI-F1 seen/unseen, A-F1
#   fig_unseen_types    TI-F1 per unseen fraud family: Stage 2 / GRPO (same reward) / STEP-IN (TIPO)
#   fig_calibration     conformal guarantee: benign false-alarm rate per language vs target epsilon
#   fig_protection      harm prevented before it happens (PHIR) and remediation rate (RR)
#   python stepin_v5/plot_system_figs5.py --out runs/stepin_v5_all5/figures
import argparse, json, os
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); A = ap.parse_args()
os.makedirs(A.out, exist_ok=True)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); O = f"{ROOT}/runs/stepin_v5_all5"
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9.5, "axes.labelsize": 10, "legend.fontsize": 8.5,
                     "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
GRID = dict(color="#D9D9D9", lw=0.6, ls=(0, (4, 3)))
LANGS = ["en", "ko", "zh", "hi", "hi-en"]; LN = {"en": "English", "ko": "Korean", "zh": "Chinese", "hi": "Hindi", "hi-en": "Hinglish"}
NUM = {}


def ok(p):
    return os.path.exists(f"{p}/eval.json")


def val(p, split, k, lang=None):
    e = json.load(open(f"{p}/eval.json")); x = e[split] if lang is None else e[split][lang]
    v = x[k]; return v["v"] if isinstance(v, dict) else v


def save(fig, name):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{A.out}/{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig); print("saved", name)


STAGE2 = [f"{O}/pol_C/bcd_w2_lr3e-4"]
GRPO_OLD = [f"{O}/grpo8", f"{O}/tipo_round2/grpo8_s1", f"{O}/tipo_round2/grpo8_s2"]
GRPO_NEW = [f"{O}/fair/grpo_G8"] + [f"{O}/curve_opt/grpo8_s{s}" for s in (1, 2)]          # seed 0 = fair/grpo_G8
TIPO_OLD = [f"{O}/pol_C/tipo_b0.1_cu0.5_xi0.5"]
TIPO_NEW = [f"{O}/tipo_round2/rep1.5_cben1", f"{O}/tipo_round2/rep1.5_cben1_s1", f"{O}/tipo_round2/rep1.5_cben1_s2"]
for L in (GRPO_OLD, GRPO_NEW, TIPO_OLD, TIPO_NEW):
    L[:] = [p for p in L if ok(p)]

# ---------------------------------------------------------------- 1. reward design
OLDC, NEWC = "#B8BEC6", "#2E8B3E"
M = [("test_uncalibrated", "TIP", "(a) Precision TIP"), ("test_uncalibrated", "TI-F1", "(b) TI-F1, seen"),
     ("test_unseen_uncalibrated", "TI-F1", "(c) TI-F1, unseen"), ("test_uncalibrated", "A-F1", "(d) A-F1, seen")]
fig, axs = plt.subplots(1, 4, figsize=(10.5, 2.8))
NUM["reward"] = {}
for ax, (sp, k, tt) in zip(axs, M):
    lo = []
    for i, (opt, old, new) in enumerate((("GRPO", GRPO_OLD, GRPO_NEW), ("TIPO", TIPO_OLD, TIPO_NEW))):
        for j, (runs, col, lab) in enumerate(((old, OLDC, "previous reward"), (new, NEWC, "event reward (ours)"))):
            v = np.array([val(p, sp, k) for p in runs]); mu = v.mean(); sd = v.std(ddof=1) if len(v) > 1 else 0
            ax.bar(i + (j - 0.5) * 0.36, mu, 0.34, yerr=sd if len(v) > 1 else None, capsize=2.5, color=col,
                   edgecolor="white", lw=1, label=lab if i == 0 else None)
            ax.text(i + (j - 0.5) * 0.36, mu + (sd if len(v) > 1 else 0) + 0.15, f"{mu:.1f}", ha="center", va="bottom", fontsize=7.5)
            lo.append(mu); NUM["reward"].setdefault(f"{k} {sp}", {})[f"{opt} {lab}"] = [round(mu, 2), round(float(sd), 2), len(v)]
    ax.set_xticks([0, 1]); ax.set_xticklabels(["GRPO", "TIPO"]); ax.set_title(tt, fontweight="bold", fontsize=9.5)
    ax.set_ylim(min(lo) - 3, max(lo) + 1.6); ax.grid(axis="y", **GRID); ax.set_axisbelow(True)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.1))
save(fig, "fig_reward_design")
NUM["reward_seeds"] = {"grpo_old": len(GRPO_OLD), "grpo_new": len(GRPO_NEW), "tipo_old": len(TIPO_OLD), "tipo_new": len(TIPO_NEW)}

# ---------------------------------------------------------------- 2. unseen fraud families
EA = {"Stage 2": "stage2", "GRPO\n(same reward)": "grpo8_newreward", "STEP-IN\n(TIPO)": "tipo_opt"}
R = {n: json.load(open(f"{O}/error_analysis/{f}_uncal.json"))["test_unseen"] for n, f in EA.items()}
types = sorted(k[5:] for k in R["Stage 2"] if k.startswith("type|"))
Mx = np.array([[R[n][f"type|{t}"]["metrics"]["TI-F1"] for n in EA] for t in types])
nc = [R["Stage 2"][f"type|{t}"]["counts"].get("fraud_calls", 0) for t in types]
order = np.argsort(Mx[:, 0]); Mx = Mx[order]; types = [types[i] for i in order]; nc = [nc[i] for i in order]
fig, ax = plt.subplots(figsize=(5.6, 0.32 * len(types) + 1.1))
im = ax.imshow(Mx, cmap="Greens", vmin=Mx.min() - 2, vmax=Mx.max() + 1, aspect="auto")
for i in range(len(types)):
    for j in range(Mx.shape[1]):
        ax.text(j, i, f"{Mx[i, j]:.1f}", ha="center", va="center", fontsize=7.5, color="white" if Mx[i, j] > Mx.mean() + 1.5 else "#1f2328")
ax.set_xticks(range(len(EA))); ax.set_xticklabels(list(EA), fontsize=8.5); ax.xaxis.tick_top()
ax.set_yticks(range(len(types))); ax.set_yticklabels([f"{t.replace('_', ' ')} ({n})" for t, n in zip(types, nc)], fontsize=8)
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.set_label("TI-F1 (%)", fontsize=8.5); cb.ax.tick_params(labelsize=7.5)
save(fig, "fig_unseen_types")
NUM["unseen_types"] = {"types": types, "calls": nc, "cols": list(EA), "TI-F1": Mx.round(2).tolist(),
                       "tipo_ge_stage2": int((Mx[:, 2] >= Mx[:, 0]).sum()), "tipo_ge_grpo": int((Mx[:, 2] >= Mx[:, 1]).sum())}

# ---------------------------------------------------------------- 3. calibration guarantee
EPS = [0.01, 0.02, 0.05, 0.10, 0.20]
cs = [e for e in EPS if ok(f"{O}/calib_sweep/eps{e:.2f}")]
if cs:
    LC = {"en": "#2563EB", "ko": "#D1495B", "zh": "#F08A24", "hi": "#2E8B3E", "hi-en": "#7C3AED"}
    fig, axs = plt.subplots(1, 2, figsize=(8.2, 3.2), sharey=True)
    NUM["calibration"] = {}
    for ax, sp, tt in zip(axs, ("test_calibrated_by_lang", "test_unseen_calibrated_by_lang"), ("(a) Seen fraud types", "(b) Unseen fraud types")):
        ax.plot([0, 22], [0, 22], color="#9CA3AF", lw=1, ls=(0, (4, 3)), label="target $\\varepsilon$")
        for L in LANGS:
            y = [val(f"{O}/calib_sweep/eps{e:.2f}", sp, "BCFAR", L) for e in cs]
            ax.plot([100 * e for e in cs], y, color=LC[L], lw=1.6, marker="o", ms=4, markeredgecolor="white", label=LN[L])
            NUM["calibration"].setdefault(sp, {})[L] = dict(zip([str(e) for e in cs], y))
        ax.set_xlim(0, 21.5); ax.set_ylim(0, 21.5); ax.set_xticks([1, 2, 5, 10, 20])
        ax.set_xlabel("Target false-alarm rate $\\varepsilon$ (%)"); ax.set_title(tt, fontweight="bold", fontsize=10)
        ax.grid(**GRID); ax.set_axisbelow(True)
    axs[0].set_ylabel("Benign calls with a false alarm (%)")
    axs[0].legend(frameon=False, loc="upper left", fontsize=8)
    save(fig, "fig_calibration")

# ---------------------------------------------------------------- 4. protection
G4 = [("Stage 2 (no RL)", STAGE2, "#F08A24"), ("GRPO, previous reward", GRPO_OLD, "#B8BEC6"),
      ("GRPO, event reward", GRPO_NEW, "#7A7A7A"), ("STEP-IN (TIPO)", TIPO_NEW, "#2E8B3E")]
fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.0), sharey=True)
NUM["protection"] = {}
for ax, (sp, tt) in zip(axs, (("test_uncalibrated", "(a) Seen fraud types"), ("test_unseen_uncalibrated", "(b) Unseen fraud types"))):
    w = 0.2
    for j, (n, runs, col) in enumerate(G4):
        for i, k in enumerate(("PHIR", "RR")):
            v = np.array([val(p, sp, k) for p in runs]); mu = v.mean()
            ax.bar(i + (j - 1.5) * w, mu, w, yerr=v.std(ddof=1) if len(v) > 1 else None, capsize=2, color=col,
                   edgecolor="white", lw=1, label=n if i == 0 else None)
            NUM["protection"].setdefault(sp, {}).setdefault(n, {})[k] = round(float(mu), 2)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Harm prevented (PHIR)", "Remediation (RR)"])
    ax.set_ylim(75, 100); ax.set_title(tt, fontweight="bold", fontsize=10); ax.grid(axis="y", **GRID); ax.set_axisbelow(True)
axs[0].set_ylabel("Rate (%)")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.08), fontsize=8)
save(fig, "fig_protection")
json.dump(NUM, open(f"{A.out}/system_figure_numbers.json", "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in NUM.items() if k != "unseen_types"}, indent=1, default=float)[:4000])
print("unseen:", NUM["unseen_types"]["tipo_ge_stage2"], "/", len(types), ">= stage2;", NUM["unseen_types"]["tipo_ge_grpo"], ">= grpo")
