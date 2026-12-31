# TIPO figures for the paper (STEP-IN v5, all five languages). Everything is read from finished runs; nothing is trained.
#   fig_zero_adv      GRPO groups with zero advantage (no learning signal), benign vs fraud calls; TIPO = 0 by construction
#   fig_frontier      precision vs earliness and TI-F1 vs A-F1: every TIPO setting, GRPO seeds, Stage 2
#   fig_err_breakdown what each warning on a fraud call is: credited / repeat / wrong type / premature
#   fig_event_timing  each protective event: answered on its first turn / later in its window / missed
#   fig_lang          TI-F1 per language: Stage 2, GRPO (3 seeds), TIPO optimised (3 seeds)
#   fig_example       one seen-test call, turn by turn, against the gold event windows
#   python stepin_v5/plot_tipo_figs5.py --out runs/stepin_v5_all5/figures
import argparse, glob, json, os, sys
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, "scripts"), os.path.join(ROOT, "stepin_v3")]
from common4 import load_split
from metrics_v2 import events_v2, _match, WARN

ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); A = ap.parse_args()
os.makedirs(A.out, exist_ok=True)
O = os.path.join(ROOT, "runs/stepin_v5_all5")
RUN = {"stage2": f"{O}/pol_C/bcd_w2_lr3e-4", "grpo": f"{O}/grpo8", "tipo_orig": f"{O}/pol_C/tipo_b0.1_cu0.5_xi0.5",
       "tipo_opt": f"{O}/tipo_round2/rep1.5_cben1"}
SEEDS = {"grpo": [f"{O}/grpo8", f"{O}/tipo_round2/grpo8_s1", f"{O}/tipo_round2/grpo8_s2"],
         "tipo_opt": [f"{O}/tipo_round2/rep1.5_cben1", f"{O}/tipo_round2/rep1.5_cben1_s1", f"{O}/tipo_round2/rep1.5_cben1_s2"]}
NAME = {"stage2": "Stage 2 (no RL)", "grpo": "GRPO ($G{=}8$)", "tipo_orig": "TIPO (original)", "tipo_opt": "TIPO (optimised)"}
COL = {"stage2": "#F08A24", "grpo": "#7A7A7A", "tipo_orig": "#86C78F", "tipo_opt": "#2E8B3E"}
ORDER = ["stage2", "grpo", "tipo_orig", "tipo_opt"]
EA = {"grpo": "grpo8"}
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9.5, "axes.labelsize": 10, "legend.fontsize": 8.5,
                     "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
GRID = dict(color="#D9D9D9", lw=0.6, ls=(0, (4, 3)))
NUM = {}


def save(fig, name):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{A.out}/{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig); print("saved", name)


def ev(path, split="test_uncalibrated"):
    e = json.load(open(f"{path}/eval.json"))
    return {k: (v["v"] if isinstance(v, dict) else v) for k, v in e[split].items()}


# ---------------------------------------------------------------- 1. zero-advantage share
za = {"fraud": [], "benign": []}
for p in SEEDS["grpo"]:
    for l in open(f"{p}/log.jsonl"):
        d = json.loads(l)
        if "zero_adv_fraud" in d:
            za["fraud"].append(d["zero_adv_fraud"]); za["benign"].append(d["zero_adv_benign"])
fig, ax = plt.subplots(figsize=(4.4, 2.9))
x = np.arange(2); w = 0.36
g = [100 * np.mean(za["benign"]), 100 * np.mean(za["fraud"])]
ge = [100 * np.std(za["benign"]), 100 * np.std(za["fraud"])]
b1 = ax.bar(x - w / 2, g, w, yerr=ge, color=COL["grpo"], capsize=3, label="GRPO ($G{=}8$)", edgecolor="white", lw=1.5)
b2 = ax.bar(x + w / 2, [0, 0], w, color=COL["tipo_opt"], label="TIPO (exact)", edgecolor="white", lw=1.5)
for r, v in zip(b1, g):
    ax.text(r.get_x() + r.get_width() / 2, v + 3, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5)
for r in b2:
    ax.text(r.get_x() + r.get_width() / 2, 2, "0%", ha="center", va="bottom", fontsize=8.5, color=COL["tipo_opt"])
ax.set_xticks(x); ax.set_xticklabels(["Benign calls", "Fraud calls"]); ax.set_ylim(0, 112)
ax.set_ylabel("Calls with zero learning signal (%)"); ax.grid(axis="y", **GRID); ax.set_axisbelow(True)
ax.legend(frameon=False, loc="upper right")
save(fig, "fig_zero_adv")
NUM["zero_adv"] = {"grpo_benign_pct": round(g[0], 2), "grpo_fraud_pct": round(g[1], 2), "epochs_x_seeds": len(za["fraud"])}

# ---------------------------------------------------------------- 2. frontier
tipo_runs = sorted(set(glob.glob(f"{O}/pol_C/tipo_*") + glob.glob(f"{O}/tipo_opt/*/") + glob.glob(f"{O}/tipo_target/rep*/")
                       + glob.glob(f"{O}/tipo_target/noK_tipo*/") + glob.glob(f"{O}/tipo_round2/rep*/")))
tipo_runs = [p.rstrip("/") for p in tipo_runs if os.path.exists(f"{p.rstrip('/')}/eval.json")]
direct = [p for p in glob.glob(f"{O}/tipo_direct/*") if os.path.exists(f"{p}/eval.json")]
fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.3))
for ax, (xk, yk, xl, yl) in zip(axs, [("NID", "TIP", "Detection delay NID (%) $\\leftarrow$ earlier", "Intervention precision TIP (%)"),
                                      ("A-F1", "TI-F1", "Action F1 A-F1 (%)", "Timely-intervention F1 TI-F1 (%)")]):
    P = [ev(p) for p in tipo_runs]
    ax.scatter([m[xk] for m in P], [m[yk] for m in P], s=22, color=COL["tipo_opt"], alpha=0.35, lw=0, label="TIPO settings")
    D = [ev(p) for p in direct]
    ax.scatter([m[xk] for m in D], [m[yk] for m in D], s=30, marker="v", facecolor="white", edgecolor=COL["tipo_opt"], lw=1.1, label="TIPO w/o Stage 2")
    Gm = [ev(p) for p in SEEDS["grpo"]]
    ax.scatter([m[xk] for m in Gm], [m[yk] for m in Gm], s=34, marker="D", color=COL["grpo"], edgecolor="white", lw=0.8, label=NAME["grpo"], zorder=4)
    for k, mk in (("stage2", "s"), ("tipo_orig", "o"), ("tipo_opt", "*")):
        m = ev(RUN[k])
        ax.scatter([m[xk]], [m[yk]], s=150 if mk == "*" else 55, marker=mk, color=COL[k], edgecolor="black", lw=0.7, label=NAME[k], zorder=5)
    ax.set_xlabel(xl); ax.set_ylabel(yl); ax.grid(**GRID); ax.set_axisbelow(True)
axs[0].invert_xaxis()
axs[0].set_title("(a) Precision vs. earliness", fontweight="bold", fontsize=10)
axs[1].set_title("(b) Timing vs. action choice", fontweight="bold", fontsize=10)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.07), fontsize=8)
save(fig, "fig_frontier")
NUM["frontier"] = {"n_tipo_settings": len(tipo_runs), "n_direct": len(direct)}

# ---------------------------------------------------------------- 3. error breakdown
KINDS = [("int_credited", "Credited", "#2E8B3E"), ("int_repeat", "Repeat (event already answered)", "#F08A24"),
         ("int_wrong_type", "Wrong action type", "#D1495B"), ("int_premature", "Premature", "#7A7A7A")]
fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.0), sharey=True)
NUM["err"] = {}
for ax, sp, tt in zip(axs, ("test", "test_unseen"), ("(a) Seen fraud types", "(b) Unseen fraud types")):
    for i, k in enumerate(ORDER):
        c = json.load(open(f"{O}/error_analysis/{EA.get(k, k)}_uncal.json"))[sp]["all"]["counts"]
        nf = c["fraud_calls"]; bot = 0
        NUM["err"].setdefault(sp, {})[k] = {kk: round(c.get(kk, 0) / nf, 3) for kk, *_ in KINDS}
        for kk, lab, col in KINDS:
            v = c.get(kk, 0) / nf
            ax.barh(i, v, left=bot, color=col, edgecolor="white", lw=1, label=lab if i == 0 else None)
            if kk in ("int_credited", "int_repeat") and v > 0.5:
                ax.text(bot + v / 2, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5, color="white")
            bot += v
    ax.set_yticks(range(len(ORDER))); ax.set_yticklabels([NAME[k] for k in ORDER]); ax.invert_yaxis()
    ax.set_xlabel("Warnings per fraud call"); ax.set_title(tt, fontweight="bold", fontsize=10)
    ax.grid(axis="x", **GRID); ax.set_axisbelow(True)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.08), fontsize=8)
save(fig, "fig_err_breakdown")

# ---------------------------------------------------------------- 4. timing of every protective event
# (the FIRST warning comes on the first turn of the first window for >90% of calls under every model, so the
#  timing differences live in the LATER events: when is each event answered, if at all?)
calls = {c["id"]: c for c in load_split("test")}
dec = {k: {json.loads(l)["id"]: json.loads(l)["uncalibrated"] for l in open(f"{RUN[k]}/decisions_test.jsonl")} for k in ORDER}
BINS = [("At window start", "#2E8B3E"), ("Later in window", "#F0C24B"), ("Missed", "#D1495B")]
fig, ax = plt.subplots(figsize=(4.9, 2.9))
NUM["event_timing"] = {}
for i, k in enumerate(ORDER):
    n = [0, 0, 0]
    for cid, c in calls.items():
        if c["variant"] != "fraud":
            continue
        evs = events_v2(c); acts = dec[k][cid]
        served = _match(evs, [(t, a) for t, a in enumerate(acts) if a in WARN])
        for j, e in enumerate(evs):
            if j not in served: n[2] += 1
            elif served[j][0] == e["l"]: n[0] += 1
            else: n[1] += 1
    fr = np.array(n) / sum(n); bot = 0
    NUM["event_timing"][k] = dict(zip([b_[0] for b_ in BINS], np.round(100 * fr, 2).tolist()))
    for v, (lab, col) in zip(fr, BINS):
        ax.barh(i, 100 * v, left=bot, color=col, edgecolor="white", lw=1, label=lab if i == 0 else None)
        if v > 0.04:
            ax.text(bot + 50 * v, i, f"{100 * v:.1f}", ha="center", va="center", fontsize=7.5, color="white" if col != "#F0C24B" else "#1f2328")
        bot += 100 * v
ax.set_yticks(range(len(ORDER))); ax.set_yticklabels([NAME[k] for k in ORDER]); ax.invert_yaxis()
ax.set_xlim(0, 100); ax.set_xlabel("Protective events, seen test (%)")
ax.legend(loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.4, -0.5), fontsize=8)
save(fig, "fig_event_timing")

# ---------------------------------------------------------------- 5. per-language TI-F1
LANGS = ["en", "ko", "zh", "hi", "hi-en"]; LN = {"en": "English", "ko": "Korean", "zh": "Chinese", "hi": "Hindi", "hi-en": "Hinglish"}
fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.0), sharey=True)
NUM["lang"] = {}
for ax, sp, tt in zip(axs, ("test_uncalibrated_by_lang", "test_unseen_uncalibrated_by_lang"), ("(a) Seen fraud types", "(b) Unseen fraud types")):
    w = 0.26
    for j, k in enumerate(["stage2", "grpo", "tipo_opt"]):
        ps = SEEDS.get(k, [RUN[k]])
        M = np.array([[json.load(open(f"{p}/eval.json"))[sp][L]["TI-F1"]["v"] if isinstance(json.load(open(f"{p}/eval.json"))[sp][L]["TI-F1"], dict)
                       else json.load(open(f"{p}/eval.json"))[sp][L]["TI-F1"] for L in LANGS] for p in ps])
        mu, sd = M.mean(0), (M.std(0, ddof=1) if len(ps) > 1 else None)
        ax.bar(np.arange(5) + (j - 1) * w, mu, w, yerr=sd, capsize=2, color=COL[k], edgecolor="white", lw=1,
               label=NAME[k] + (" (3 seeds)" if len(ps) > 1 else ""))
        NUM["lang"].setdefault(sp, {})[k] = dict(zip(LANGS, np.round(mu, 2).tolist()))
    ax.set_xticks(range(5)); ax.set_xticklabels([LN[L] for L in LANGS]); ax.set_ylim(78, 93)
    ax.set_title(tt, fontweight="bold", fontsize=10); ax.grid(axis="y", **GRID); ax.set_axisbelow(True)
axs[0].set_ylabel("TI-F1 (%)")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.08), fontsize=8)
save(fig, "fig_lang")

# ---------------------------------------------------------------- 6. example call
AC = {"NONE": "#F3F4F6", "CAUTION": "#FCD34D", "STRONG": "#F08A24", "REMEDIATE": "#D1495B"}


def kinds(c, acts):
    evs = events_v2(c); ints = [(t, a) for t, a in enumerate(acts) if a in WARN]
    used = {t for t, _ in _match(evs, ints).values()}
    return evs, {t: ("ok" if t in used else "bad") for t, _ in ints}


best = None
for cid, c in calls.items():
    if c["variant"] != "fraud" or not 10 <= len(c["turns"]) <= 18 or not c["id"].startswith("en_"):
        continue
    evs, ko = kinds(c, dec["tipo_opt"][cid])
    if not evs or len(evs) < 2 or "bad" in ko.values() or sum(v == "ok" for v in ko.values()) < len(evs):
        continue
    _, kg = kinds(c, dec["grpo"][cid]); _, ks = kinds(c, dec["stage2"][cid])
    score = sum(v == "bad" for v in kg.values()) + sum(v == "bad" for v in ks.values())
    if best is None or score > best[0]:
        best = (score, cid)
cid = best[1]; c = calls[cid]; T = len(c["turns"]); evs = events_v2(c)
rows = [("Gold label", [t["action"] for t in c["turns"]])] + [(NAME[k], dec[k][cid]) for k in ("stage2", "grpo", "tipo_opt")]
fig, ax = plt.subplots(figsize=(8.6, 2.4))
for e in evs:
    ax.add_patch(Rectangle((e["l"] - 0.5, -0.6), e["v"] - e["l"] + 1, len(rows) + 0.2, color="#2E8B3E", alpha=0.08, lw=0))
for i, (n, acts) in enumerate(rows):
    _, kd = kinds(c, acts) if i else (None, {})
    for t, a in enumerate(acts):
        ax.add_patch(Rectangle((t - 0.42, i - 0.38), 0.84, 0.76, facecolor=AC[a], edgecolor="#111827" if kd.get(t) == "ok" else "white", lw=1.3))
        if kd.get(t) == "bad":
            ax.text(t, i, "×", ha="center", va="center", fontsize=9, color="white", fontweight="bold")
ax.set_xlim(-0.6, T - 0.4); ax.set_ylim(len(rows) - 0.4, -0.6)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows])
ax.set_xticks(range(T)); ax.set_xticklabels([("C" if t["speaker"] in ("caller", "fraud", "scammer") else "V") + str(i) for i, t in enumerate(c["turns"])] if "speaker" in c["turns"][0] else range(T), fontsize=7)
ax.set_xlabel("Turn"); ax.tick_params(length=0)
for s in ("left", "bottom"):
    ax.spines[s].set_visible(False)
from matplotlib.patches import Patch
hl = [Patch(facecolor=AC[a], label=a.title() if a != "NONE" else "No action") for a in AC] + \
     [Patch(facecolor="white", edgecolor="#111827", label="credited"), Patch(facecolor="#2E8B3E", alpha=0.15, label="event window")]
ax.legend(handles=hl, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.62), fontsize=7.5)
save(fig, "fig_example")
NUM["example"] = {"call": cid, "fraud_type": c["fraud_type"], "turns": T, "events": [(e["l"], e["v"], e["gold"]) for e in evs],
                  "errors_stage2_grpo": best[0]}
json.dump(NUM, open(f"{A.out}/figure_numbers.json", "w"), indent=1)
print(json.dumps(NUM, indent=1))
