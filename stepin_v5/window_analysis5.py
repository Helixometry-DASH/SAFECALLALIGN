# Intervention-window length analysis: every protective event grouped by how many turns the policy has to act
# (window length v - l + 1); per group, the share of events answered in time (hit) and the mean normalised delay
# (t - l)/(v - l + 1) of the answering intervention. Deployed (calibrated, eps 5%) decisions; seen + unseen tests.
#   python stepin_v5/window_analysis5.py
import json, os, sys, collections
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, "scripts"), os.path.join(ROOT, "stepin_v3")]
from common4 import load_split
from metrics_v2 import events_v2, _match, WARN
O = f"{ROOT}/runs/stepin_v5_all5"
M = {"Stage 2": "pol_C/bcd_w2_lr3e-4", "GRPO, previous reward": "grpo8", "GRPO, event reward": "fair/grpo_G8",
     "STEP-IN (TIPO)": ["tipo_round2/rep1.5_cben1", "tipo_round2/rep1.5_cben1_s1", "tipo_round2/rep1.5_cben1_s2"]}
import argparse
ap = argparse.ArgumentParser(); ap.add_argument("--extra", default="", help="name=run_dir[,run_dir...] (relative to runs/stepin_v5_all5)")
ap.add_argument("--plot", action="store_true"); A = ap.parse_args()
if A.extra:
    n_, ps_ = A.extra.split("=", 1); M[n_] = ps_.split(",")
BINS = [("1", 1, 1), ("2-3", 2, 3), ("4-6", 4, 6), ("7+", 7, 999)]
def binof(n): return next(b for b, lo, hi in BINS if lo <= n <= hi)
out = {}
for split in ("test", "test_unseen"):
    calls = [c for c in load_split(split) if c["variant"] == "fraud"]; EV = {c["id"]: events_v2(c) for c in calls}
    cnt = collections.Counter(binof(e["v"] - e["l"] + 1) for evs in EV.values() for e in evs)
    out[split] = {"events": {b: cnt[b] for b, _, _ in BINS}}
    for name, ps in M.items():
        ps = ps if isinstance(ps, list) else [ps]; agg = collections.defaultdict(list)
        for p in ps:
            dec = {json.loads(l)["id"]: json.loads(l)["calibrated"] for l in open(f"{O}/{p}/decisions_{split}.jsonl")}
            H = collections.Counter(); N = collections.Counter(); D = collections.defaultdict(float)
            for c in calls:
                evs = EV[c["id"]]; acts = dec[c["id"]]
                served = _match(evs, [(t, a) for t, a in enumerate(acts) if a in WARN])
                for k, e in enumerate(evs):
                    b = binof(e["v"] - e["l"] + 1); N[b] += 1
                    if k in served: H[b] += 1; D[b] += (served[k][0] - e["l"]) / (e["v"] - e["l"] + 1)
            for b, _, _ in BINS:
                agg[b].append((100 * H[b] / max(N[b], 1), 100 * D[b] / max(H[b], 1)))
        out[split][name] = {b: {"hit": round(sum(x[0] for x in v) / len(v), 2), "delay": round(sum(x[1] for x in v) / len(v), 2)} for b, v in agg.items()}
json.dump(out, open(f"{O}/figures/window_analysis.json", "w"), indent=1)
for split, R in out.items():
    print(f"\n{split}: events per window length {R['events']}")
    for n in M:
        print(f"  {n:24s} " + "  ".join(f"{b:>3}: hit {R[n][b]['hit']:5.1f} delay {R[n][b]['delay']:4.1f}" for b, _, _ in BINS))

if A.plot:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, numpy as np
    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 11, "legend.fontsize": 9.5, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    COL = {"Stage 2": "#F08A24", "GRPO, previous reward": "#B8BEC6", "GRPO, event reward": "#7A7A7A", "STEP-IN (TIPO)": "#2E8B3E"}
    names = list(M); cols = [COL.get(n, "#1F6F43") for n in names]
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.2), sharey=False)
    for ax, (split, tt) in zip(axs, (("test", "(a) Seen fraud types"), ("test_unseen", "(b) Unseen fraud types"))):
        R = out[split]; x = np.arange(len(BINS)); w = 0.8 / len(names)
        for j, (n, c) in enumerate(zip(names, cols)):
            ax.bar(x + (j - (len(names) - 1) / 2) * w, [R[n][b]["hit"] for b, _, _ in BINS], w, color=c, edgecolor="white", lw=0.8, label=n)
        ax.set_xticks(x); ax.set_xticklabels([f"{b} turn{'s' if b != '1' else ''}" for b, _, _ in BINS])
        lo = min(R[n][b]["hit"] for n in names for b, _, _ in BINS); ax.set_ylim(lo - 3, 100)
        ax.set_title(tt, fontweight="bold", fontsize=11); ax.grid(axis="y", color="#D9D9D9", lw=0.6, ls=(0, (4, 3))); ax.set_axisbelow(True)
    axs[0].set_ylabel("Events answered in time (%)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(names), frameon=False, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    for e in ("png", "pdf"): fig.savefig(f"{O}/figures/fig_window.{e}", dpi=300, bbox_inches="tight")
    print("saved fig_window")
